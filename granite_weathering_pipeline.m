%% granite_weathering_pipeline.m
% MATLAB R2025a/b
% Granite core weathering D1~D5 classification pipeline (train/infer in one file)
% - Filename parsing only (no JSON)
% - Group split to prevent leakage
% - Lux metadata (3-bin)
% - RGB/HSV/CIELAB distribution feature extraction for optional fusion

clear; clc;

%% =========================
% User-editable parameters
% ==========================
P.mode = "train";                     % "train" | "infer"
P.dataDir = fullfile(pwd, "data");    % training image root (recursive)
P.inferDir = fullfile(pwd, "infer");  % inference image root (recursive)
P.outDir = fullfile(pwd, "results", datestr(now,'yyyymmdd_HHMMSS'));
P.modelPath = fullfile(pwd, "results", "latest_model.mat");

P.arch = "resnet18";                  % "resnet18" | "resnet50"
P.inputSize = [224 224 3];
P.maxEpochs = 20;
P.initMiniBatch = 16;                  % OOM-safe auto shrink
P.minMiniBatch = 2;
P.initialLearnRate = 1e-4;
P.weightDecay = 1e-4;
P.valRatio = 0.2;
P.trainRatio = 0.8;                    % of train+val pool
P.seed = 42;
P.useCPUFallback = true;
P.executionEnvironment = "auto";      % "auto" | "gpu" | "cpu"

% ROI/Mask settings (optional)
P.useMask = false;
P.maskSuffix = "_mask";               % mask file naming convention: <name>_mask.png
P.maskThreshold = 0.5;

% Augmentation (lightweight)
P.augRandXReflection = true;
P.augRandRotation = [-8 8];
P.augRandXTranslation = [-8 8];
P.augRandYTranslation = [-8 8];

% Optional late-fusion (CNN probabilities + distribution features + luxBin)
P.enableAuxFusion = false;
P.auxModel = "ecoc";                  % "ecoc" (default)

% Filename parsing regex (edit to your dataset convention)
P.regexLabel = '(?<label>D[1-5])';
P.regexLux = '(?:(?:lux|lx)[-_]?(?<lux>\d+(?:\.\d+)?))|(?:(?<lux2>\d+(?:\.\d+)?)[-_]?(?:lux|lx))';
P.regexGroup = '(?:core|sample|bore|grp|g)[-_]?(?<gid>[A-Za-z0-9]+)';

% Supported image extensions
P.exts = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'};

%% Create output directories
if ~isfolder(P.outDir)
    mkdir(P.outDir);
end
if ~isfolder(fullfile(P.outDir, "fig"))
    mkdir(fullfile(P.outDir, "fig"));
end
if ~isfolder(fullfile(P.outDir, "table"))
    mkdir(fullfile(P.outDir, "table"));
end
if ~isfolder(fullfile(P.outDir, "model"))
    mkdir(fullfile(P.outDir, "model"));
end

rng(P.seed);

switch lower(P.mode)
    case "train"
        runTrain(P);
    case "infer"
        runInfer(P);
    otherwise
        error('Unknown mode: %s', P.mode);
end

%% =========================
% Local functions
% ==========================
function runTrain(P)
    fprintf('[INFO] Train mode start\n');

    T = buildManifest(P.dataDir, P);
    if isempty(T)
        error('No valid images found from: %s', P.dataDir);
    end

    writetable(T, fullfile(P.outDir, "table", "manifest_all.csv"));
    writetable(T, fullfile(P.outDir, "table", "manifest_all.xlsx"));

    [idxTrain, idxVal, idxTest] = groupSplitIndices(T, P);
    TTrain = T(idxTrain,:);
    TVal = T(idxVal,:);
    TTest = T(idxTest,:);

    writetable(TTrain, fullfile(P.outDir, "table", "manifest_train.csv"));
    writetable(TVal, fullfile(P.outDir, "table", "manifest_val.csv"));
    writetable(TTest, fullfile(P.outDir, "table", "manifest_test.csv"));

    imdsTrain = imageDatastore(TTrain.filepath, 'Labels', categorical(TTrain.label));
    imdsVal = imageDatastore(TVal.filepath, 'Labels', categorical(TVal.label));
    imdsTest = imageDatastore(TTest.filepath, 'Labels', categorical(TTest.label));

    [netLgraph, classNames] = buildNet(P.arch);
    nClass = numel(classNames);

    aug = imageDataAugmenter( ...
        'RandXReflection', P.augRandXReflection, ...
        'RandRotation', P.augRandRotation, ...
        'RandXTranslation', P.augRandXTranslation, ...
        'RandYTranslation', P.augRandYTranslation);

    augTrain = augmentedImageDatastore(P.inputSize, imdsTrain, ...
        'DataAugmentation', aug, ...
        'ColorPreprocessing', 'none', ...
        'OutputSizeMode', 'resize');
    augVal = augmentedImageDatastore(P.inputSize, imdsVal, ...
        'ColorPreprocessing', 'none', ...
        'OutputSizeMode', 'resize');
    augTest = augmentedImageDatastore(P.inputSize, imdsTest, ...
        'ColorPreprocessing', 'none', ...
        'OutputSizeMode', 'resize');

    classWeights = inverseFrequencyWeights(categorical(TTrain.label), classNames);
    netLgraph = replaceClassificationLayerWithWeights(netLgraph, classNames, classWeights);

    [trainedNet, trainInfo, usedMB, usedEnv] = trainWithOOMRecovery(netLgraph, augTrain, augVal, P);

    [YPred, score] = classify(trainedNet, augTest, 'MiniBatchSize', usedMB, 'ExecutionEnvironment', usedEnv);
    YTrue = categorical(TTest.label, classNames);

    [acc, wF1, perClass] = evalMetrics(YTrue, YPred, classNames);
    cm = confusionmat(YTrue, YPred, 'Order', categorical(classNames));

    f = figure('Visible','off');
    confusionchart(categorical(classNames), categorical(classNames), cm, 'RowSummary','row-normalized','ColumnSummary','column-normalized');
    title(sprintf('Confusion Matrix | Acc=%.4f | wF1=%.4f', acc, wF1));
    saveas(f, fullfile(P.outDir, "fig", "confusion_matrix.png"));
    close(f);

    metricsTbl = table((1:nClass)', string(classNames(:)), perClass.precision(:), perClass.recall(:), perClass.f1(:), ...
        'VariableNames', {'classIdx','className','precision','recall','f1'});
    writetable(metricsTbl, fullfile(P.outDir, "table", "per_class_metrics.csv"));
    writetable(metricsTbl, fullfile(P.outDir, "table", "per_class_metrics.xlsx"));

    summaryTbl = table(acc, wF1, usedMB, string(usedEnv), string(P.arch), P.maxEpochs, ...
        'VariableNames', {'accuracy','weightedF1','miniBatchUsed','executionEnv','arch','maxEpochs'});
    writetable(summaryTbl, fullfile(P.outDir, "table", "summary_metrics.csv"));
    writetable(summaryTbl, fullfile(P.outDir, "table", "summary_metrics.xlsx"));

    predTbl = table(string(TTest.filepath), string(YTrue), string(YPred), ...
        max(score, [], 2), ...
        'VariableNames', {'filepath','yTrue','yPred','conf'});
    writetable(predTbl, fullfile(P.outDir, "table", "test_predictions.csv"));
    writetable(predTbl, fullfile(P.outDir, "table", "test_predictions.xlsx"));

    auxFusion = [];
    if P.enableAuxFusion
        try
            auxFusion = trainAuxFusionModel(trainedNet, TTrain, TVal, TTest, P, classNames, usedMB, usedEnv);
        catch ME
            warning(ME.identifier, '%s', ME.message);
        end
    end

    model = struct();
    model.net = trainedNet;
    model.classNames = classNames;
    model.params = P;
    model.trainInfo = trainInfo;
    model.metrics = struct('accuracy', acc, 'weightedF1', wF1, 'perClass', perClass, 'cm', cm);
    model.auxFusion = auxFusion;

    modelMat = fullfile(P.outDir, "model", "granite_weathering_model.mat");
    save(modelMat, 'model', '-v7.3');
    copyfile(modelMat, P.modelPath);

    fprintf('[INFO] Done. Acc=%.4f | wF1=%.4f\n', acc, wF1);
    fprintf('[INFO] Saved model: %s\n', modelMat);
end

function runInfer(P)
    fprintf('[INFO] Infer mode start\n');
    if ~isfile(P.modelPath)
        error('Model not found: %s', P.modelPath);
    end

    S = load(P.modelPath, 'model');
    model = S.model;
    net = model.net;
    classNames = model.classNames;

    T = buildManifest(P.inferDir, model.params);
    if isempty(T)
        error('No valid inference images found from: %s', P.inferDir);
    end

    imds = imageDatastore(T.filepath);
    aug = augmentedImageDatastore(model.params.inputSize, imds, 'OutputSizeMode','resize');
    [YPred, score] = classify(net, aug, 'MiniBatchSize', max(2, model.params.minMiniBatch), 'ExecutionEnvironment', model.params.executionEnvironment);

    inferTbl = table(string(T.filepath), string(YPred), max(score, [], 2), ...
        'VariableNames', {'filepath','predLabel','confidence'});

    writetable(inferTbl, fullfile(P.outDir, "table", "infer_predictions.csv"));
    writetable(inferTbl, fullfile(P.outDir, "table", "infer_predictions.xlsx"));

    save(fullfile(P.outDir, "model", "infer_result.mat"), 'inferTbl', 'score', '-v7.3');
    fprintf('[INFO] Inference completed: %d images\n', height(inferTbl));
end

function T = buildManifest(rootDir, P)
    files = listImageFiles(rootDir, P.exts);
    n = numel(files);
    rows = cell(n, 1);

    for i = 1:n
        fp = files{i};
        [~, name, ext] = fileparts(fp);
        fname = string([name, ext]);

        parsed = parseFileMeta(fname, P);
        if parsed.valid
            rows{i} = {string(fp), fname, string(parsed.label), string(parsed.groupId), parsed.lux, parsed.luxBin};
        else
            rows{i} = {string(fp), fname, "", "", NaN, "U"};
        end
    end

    C = vertcat(rows{:});
    T = cell2table(C, 'VariableNames', {'filepath','filename','label','groupId','lux','luxBin'});

    validMask = strlength(T.label) > 0;
    T = T(validMask,:);

    if isempty(T)
        return;
    end

    % ROI/mask optional pre-check
    if P.useMask
        for i = 1:height(T)
            T.maskPath(i,1) = string(inferMaskPath(T.filepath(i), P.maskSuffix));
        end
    end

    % Distribution feature extraction (no mean-only dependency)
    feat = extractDistFeaturesBatch(T.filepath);
    T = [T feat];
end

function files = listImageFiles(rootDir, exts)
    files = {};
    for k = 1:numel(exts)
        d = dir(fullfile(rootDir, "**", ['*', exts{k}]));
        if ~isempty(d)
            files = [files; fullfile({d.folder}', {d.name}')]; %#ok<AGROW>
        end
    end
    files = unique(files, 'stable');
end

function parsed = parseFileMeta(fname, P)
    txt = char(fname);
    parsed = struct('valid', false, 'label', '', 'groupId', '', 'lux', NaN, 'luxBin', "U");

    m1 = regexp(txt, P.regexLabel, 'names', 'once', 'ignorecase');
    if isempty(m1) || ~isfield(m1, 'label')
        return;
    end
    label = upper(string(m1.label));
    if ~any(label == ["D1","D2","D3","D4","D5"])
        return;
    end

    m2 = regexp(txt, P.regexGroup, 'names', 'once', 'ignorecase');
    if isempty(m2) || ~isfield(m2, 'gid')
        groupId = fallbackGroupFromName(fname);
    else
        groupId = "G_" + string(m2.gid);
    end

    m3 = regexp(txt, P.regexLux, 'names', 'once', 'ignorecase');
    lux = NaN;
    if ~isempty(m3)
        if isfield(m3, 'lux') && ~isempty(m3.lux)
            lux = str2double(string(m3.lux));
        elseif isfield(m3, 'lux2') && ~isempty(m3.lux2)
            lux = str2double(string(m3.lux2));
        end
    end

    luxBin = binLux3(lux);

    parsed.valid = true;
    parsed.label = char(label);
    parsed.groupId = char(groupId);
    parsed.lux = lux;
    parsed.luxBin = luxBin;
end

function gid = fallbackGroupFromName(fname)
    base = regexprep(string(fname), '\.[A-Za-z0-9]+$', '');
    token = regexp(base, '^[^_\-]+', 'match', 'once');
    if isempty(token)
        token = base;
    end
    gid = "FG_" + token;
end

function b = binLux3(lux)
    if isnan(lux)
        b = "U";
        return;
    end
    if lux < 300
        b = "L";
    elseif lux < 700
        b = "M";
    else
        b = "H";
    end
end

function featTbl = extractDistFeaturesBatch(filepaths)
    n = numel(filepaths);
    F = nan(n, 30);
    names = [ ...
        "r_p05","r_p50","r_p95","r_iqr", ...
        "g_p05","g_p50","g_p95","g_iqr", ...
        "b_p05","b_p50","b_p95","b_iqr", ...
        "h_p05","h_p50","h_p95","h_iqr", ...
        "s_p05","s_p50","s_p95","s_iqr", ...
        "v_p05","v_p50","v_p95","v_iqr", ...
        "labL_p50","laba_p50","labb_p50", ...
        "ab_radius_p50","ab_theta_iqr","ab_iqr_radius" ...
    ];

    for i = 1:n
        try
            I = imread(filepaths{i});
            if size(I,3) == 1
                I = repmat(I,1,1,3);
            end
            I = im2single(I);

            rgb = reshape(I, [], 3);
            hsv = rgb2hsv(I);
            hsvv = reshape(hsv, [], 3);
            lab = rgb2lab(I);
            labv = reshape(lab, [], 3);

            r = distStat(rgb(:,1)); g = distStat(rgb(:,2)); b = distStat(rgb(:,3));
            h = distStat(hsvv(:,1)); s = distStat(hsvv(:,2)); v = distStat(hsvv(:,3));

            a = labv(:,2); bb = labv(:,3);
            rad = hypot(a, bb);
            theta = atan2(bb, a);

            labL_p50 = prctile(labv(:,1),50);
            laba_p50 = prctile(a,50);
            labb_p50 = prctile(bb,50);
            ab_radius_p50 = prctile(rad,50);
            ab_theta_iqr = iqr(theta);
            ab_iqr_radius = iqr(rad);

            F(i,:) = [r g b h s v labL_p50 laba_p50 labb_p50 ab_radius_p50 ab_theta_iqr ab_iqr_radius];
        catch ME
            warning(ME.identifier, '%s', ME.message);
        end
    end
    featTbl = array2table(F, 'VariableNames', cellstr(names));
end

function s = distStat(x)
    s = [prctile(x,5), prctile(x,50), prctile(x,95), iqr(x)];
end

function [idxTrain, idxVal, idxTest] = groupSplitIndices(T, P)
    groups = unique(T.groupId, 'stable');
    nG = numel(groups);

    % group-level label (majority)
    gLabel = strings(nG,1);
    for i = 1:nG
        m = T.groupId == groups(i);
        gLabel(i) = mode(categorical(T.label(m))).string;
    end

    rng(P.seed);
    idxG = randperm(nG);
    groups = groups(idxG);
    gLabel = gLabel(idxG);

    % split by class-wise group count
    trainG = strings(0,1); valG = strings(0,1); testG = strings(0,1);
    classes = ["D1","D2","D3","D4","D5"];
    for c = classes
        gc = groups(gLabel == c);
        n = numel(gc);
        nTrainVal = max(1, round(n * (1 - P.valRatio)));
        nTrain = max(1, round(nTrainVal * P.trainRatio));
        nTrain = min(nTrain, n);
        nVal = max(0, nTrainVal - nTrain);

        trainG = [trainG; gc(1:nTrain)]; %#ok<AGROW>
        if nVal > 0
            valG = [valG; gc(nTrain+1:nTrain+nVal)]; %#ok<AGROW>
        end
        if nTrain+nVal < n
            testG = [testG; gc(nTrain+nVal+1:end)]; %#ok<AGROW>
        end
    end

    % back-fill empty split safeguards
    if isempty(valG)
        valG = trainG(1:min(1, numel(trainG)));
    end
    if isempty(testG)
        testG = valG(1:min(1, numel(valG)));
    end

    idxTrain = ismember(T.groupId, trainG);
    idxVal = ismember(T.groupId, valG) & ~idxTrain;
    idxTest = ismember(T.groupId, testG) & ~(idxTrain | idxVal);

    if ~any(idxTest)
        rest = find(~idxTrain & ~idxVal);
        if ~isempty(rest)
            idxTest(rest(1)) = true;
        end
    end
end

function [lgraph, classNames] = buildNet(arch)
    classNames = categorical(["D1","D2","D3","D4","D5"]);

    switch lower(arch)
        case "resnet18"
            net = resnet18;
            lgraph = layerGraph(net);
            lgraph = replaceLayer(lgraph, 'fc1000', fullyConnectedLayer(5, 'Name', 'fc5'));
            lgraph = replaceLayer(lgraph, 'ClassificationLayer_predictions', classificationLayer('Name', 'classoutput'));
        case "resnet50"
            net = resnet50;
            lgraph = layerGraph(net);
            lgraph = replaceLayer(lgraph, 'fc1000', fullyConnectedLayer(5, 'Name', 'fc5'));
            lgraph = replaceLayer(lgraph, 'ClassificationLayer_fc1000', classificationLayer('Name', 'classoutput'));
        otherwise
            error('Unsupported architecture: %s', arch);
    end
end

function w = inverseFrequencyWeights(y, classNames)
    y = categorical(y, classNames);
    cnt = countcats(y);
    cnt(cnt==0) = 1;
    invCnt = 1 ./ cnt;
    w = invCnt / sum(invCnt) * numel(cnt);
end

function lgraph = replaceClassificationLayerWithWeights(lgraph, classNames, weights)
    layers = lgraph.Layers;
    idx = find(arrayfun(@(x) isa(x,'nnet.cnn.layer.ClassificationOutputLayer'), layers), 1, 'last');
    if isempty(idx)
        return;
    end
    old = layers(idx);
    new = classificationLayer('Name', old.Name, 'Classes', classNames, 'ClassWeights', weights);
    lgraph = replaceLayer(lgraph, old.Name, new);
end

function [net, info, usedMB, usedEnv] = trainWithOOMRecovery(lgraph, augTrain, augVal, P)
    usedMB = P.initMiniBatch;
    usedEnv = P.executionEnvironment;

    while usedMB >= P.minMiniBatch
        try
            opts = trainingOptions('adam', ...
                'InitialLearnRate', P.initialLearnRate, ...
                'MaxEpochs', P.maxEpochs, ...
                'MiniBatchSize', usedMB, ...
                'Shuffle', 'every-epoch', ...
                'ValidationData', augVal, ...
                'ValidationFrequency', 50, ...
                'ExecutionEnvironment', usedEnv, ...
                'L2Regularization', P.weightDecay, ...
                'Verbose', true, ...
                'Plots', 'none');
            [net, info] = trainNetwork(augTrain, lgraph, opts);
            return;
        catch ME
            isOOM = contains(lower(ME.message), 'out of memory') || contains(lower(ME.identifier), 'outofmemory');
            if ~isOOM
                rethrow(ME);
            end

            warning(ME.identifier, '%s', ME.message);
            usedMB = floor(usedMB / 2);

            if usedMB < P.minMiniBatch && P.useCPUFallback && usedEnv ~= "cpu"
                usedEnv = "cpu";
                usedMB = max(P.minMiniBatch, 2);
            end
        end
    end

    error('Training failed due to repeated OOM.');
end

function [acc, weightedF1, perClass] = evalMetrics(YTrue, YPred, classNames)
    YTrue = categorical(YTrue, classNames);
    YPred = categorical(YPred, classNames);

    cm = confusionmat(YTrue, YPred, 'Order', classNames);
    total = sum(cm, 'all');
    acc = sum(diag(cm)) / max(total, 1);

    n = size(cm,1);
    precision = zeros(n,1);
    recall = zeros(n,1);
    f1 = zeros(n,1);
    support = sum(cm,2);

    for i = 1:n
        tp = cm(i,i);
        fp = sum(cm(:,i)) - tp;
        fn = sum(cm(i,:)) - tp;
        precision(i) = tp / max(tp + fp, eps);
        recall(i) = tp / max(tp + fn, eps);
        f1(i) = 2 * precision(i) * recall(i) / max(precision(i) + recall(i), eps);
    end

    weightedF1 = sum(f1 .* support) / max(sum(support), 1);
    perClass = struct('precision', precision, 'recall', recall, 'f1', f1, 'support', support);
end

function auxFusion = trainAuxFusionModel(net, TTrain, TVal, TTest, P, classNames, mb, env)
    fprintf('[INFO] Optional auxiliary fusion model training\n');
    auxFusion = struct('enabled', true, 'model', []);

    [XTrain, yTrain] = buildFusionSet(net, TTrain, P, classNames, mb, env);
    [XVal, yVal] = buildFusionSet(net, TVal, P, classNames, mb, env);
    [XTest, yTest] = buildFusionSet(net, TTest, P, classNames, mb, env);

    X = [XTrain; XVal];
    y = [yTrain; yVal];

    switch lower(P.auxModel)
        case "ecoc"
            mdl = fitcecoc(X, y, 'Coding', 'onevsall', 'Learners', 'linear');
        otherwise
            error('Unsupported aux model: %s', P.auxModel);
    end

    yPred = predict(mdl, XTest);
    [acc, wF1, ~] = evalMetrics(yTest, yPred, classNames);

    auxFusion.model = mdl;
    auxFusion.testAccuracy = acc;
    auxFusion.testWeightedF1 = wF1;

    save(fullfile(P.outDir, "model", "aux_fusion_model.mat"), 'auxFusion', '-v7.3');
end

function [X, y] = buildFusionSet(net, T, P, classNames, mb, env)
    imds = imageDatastore(T.filepath, 'Labels', categorical(T.label, classNames));
    aug = augmentedImageDatastore(P.inputSize, imds, 'OutputSizeMode','resize');
    [~, score] = classify(net, aug, 'MiniBatchSize', mb, 'ExecutionEnvironment', env);

    luxMap = containers.Map({'L','M','H','U'}, [0 1 2 -1]);
    luxVec = zeros(height(T),1);
    for i = 1:height(T)
        key = char(T.luxBin(i));
        if isKey(luxMap, key)
            luxVec(i) = luxMap(key);
        else
            luxVec(i) = -1;
        end
    end

    featCols = startsWith(T.Properties.VariableNames, {'r_','g_','b_','h_','s_','v_','lab','ab_'});
    auxFeat = table2array(T(:, featCols));

    X = [score, auxFeat, luxVec];
    y = categorical(T.label, classNames);
end

function mp = inferMaskPath(imgPath, suffix)
    [f, n, ~] = fileparts(imgPath);
    mp = fullfile(f, n + suffix + ".png");
end

%% =========================
% Execution examples
% ==========================
% 1) Train:
%    P.mode = "train";
%    P.dataDir = "D:\\granite_dataset\\images";
%    granite_weathering_pipeline
%
% 2) Infer:
%    P.mode = "infer";
%    P.modelPath = "D:\\granite_project\\results\\latest_model.mat";
%    P.inferDir = "D:\\granite_dataset\\new_images";
%    granite_weathering_pipeline
%
% TODO/TBD:
% - Mask-based ROI crop/apply is stubbed via P.useMask and inferMaskPath. Implement dataset-specific mask usage if needed.
% - Filename regex may need adjustment depending on actual naming convention.
