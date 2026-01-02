function [statsCsv, outXlsx] = resnet18_d1d5(imgRoots, jsonRoots, outRoot, opts)
% resnet18_d1d5 (ONE-FILE ALL-IN-ONE, R2025a)
% -------------------------------------------------------------------------
% 목적:
%   - 화성암(또는 지정된 이미지) 풍화도 D1~D5 분류
%   - ResNet-18 이미지 모델 학습/평가 + (옵션) JSON 메타 fusion(MLP)
%   - results\YYYYMMDD_HHMMSS_<RUN_TAG>\{ckpt,logs,models,plots,reports} 산출
%
% 라벨/메타 입력(JSON 예):
%   {
%     "rw": "D1~2",
%     "ISO": 500,
%     "lux": 8000,
%     "shutter_speed": "1/80",
%     "fstop": null,
%     "humidity": "건조",
%     "rock_type1": "화성암",
%     "rock_type2": "화강암"
%   }
%
% 개선 반영:
%   (1) Robust ReadFcn: 손상 이미지 있어도 학습 중단 방지 + BAD_IMAGES 로그
%   (2) Meta encoding 결측 대치값을 변환 "후" 공간 기준으로 fit/apply 일관(FIX)
%   (3) Fusion 평가 시 CombinedDatastore -> predictor만 classify에 전달(FIX)
%   (4) JSON 디코드 실패 로그 + JSON 필드 스캔 요약(logs\JSON_FIELDS_summary.csv)
%   (5) rw "D1~2" 범위 표기 지원(평균 반올림 -> 단일 Dk)
%   (6) humidity가 문자열("건조" 등)인 경우 숫자 매핑 + humidity_state 범주형 추가
%   (7) (FIX) splitStratifiedByGroup_local: 빈 object_id 채움 로직 차원 불일치 수정
%
% 출력:
%   statsCsv : reports\INVENTORY_D1D5_image_json.csv
%   outXlsx  : reports\REPORT_resnet18_d1d5_light.xlsx
% -------------------------------------------------------------------------
arguments
    imgRoots {mustBeTextLikeOrEmpty} = defaultImgRoots_local()
    jsonRoots {mustBeTextLikeOrEmpty} = defaultJsonRoots_local()
    outRoot {mustBeTextLikeOrEmpty} = ""

    opts.RUN_TAG (1,1) string = "ResNet18_GraniteWeathering"
    opts.IMG_EXT {mustBeStringCellstr} = [".jpg",".jpeg",".png",".tif",".tiff"]
    opts.RECURSIVE (1,1) logical = true
    opts.CHUNK_BUILD (1,1) double {mustBeGreaterThanOrEqual(opts.CHUNK_BUILD,500)} = 5000
    opts.MAX_IMAGES (1,1) double {mustBeGreaterThanOrEqual(opts.MAX_IMAGES,1)} = inf

    opts.INDEX_OBJECT_ID (1,1) logical = true
    opts.GROUP_BY_OBJECT_ID (1,1) logical = true

    opts.TRAIN_RATIO (1,1) double {mustBeGreaterThan(opts.TRAIN_RATIO,0), mustBeLessThan(opts.TRAIN_RATIO,1)} = 0.70
    opts.VAL_RATIO (1,1) double {mustBeGreaterThan(opts.VAL_RATIO,0), mustBeLessThan(opts.VAL_RATIO,1)} = 0.15
    opts.TEST_RATIO (1,1) double {mustBeGreaterThan(opts.TEST_RATIO,0), mustBeLessThan(opts.TEST_RATIO,1)} = 0.15
    opts.RNG_SEED (1,1) double = 42

    opts.EXEC_ENV (1,1) string {mustBeMember(opts.EXEC_ENV, ["auto","gpu","cpu"])} = "auto"
    opts.IMAGE_SIZE (1,3) double = [224 224 3]

    % augmentation
    opts.DO_AUG (1,1) logical = true
    opts.AUG_ROT (1,2) double = [-10 10]
    opts.AUG_TRANS (1,2) double = [-10 10]
    opts.AUG_SCALE (1,2) double = [1.00 1.00]
    opts.AUG_SHEAR (1,2) double = [0 0]

    opts.DO_COLOR_JITTER (1,1) logical = false
    opts.CJ_BRIGHT (1,1) double {mustBeGreaterThanOrEqual(opts.CJ_BRIGHT,0), mustBeLessThanOrEqual(opts.CJ_BRIGHT,0.5)} = 0.10
    opts.CJ_CONTR (1,1) double {mustBeGreaterThanOrEqual(opts.CJ_CONTR,0), mustBeLessThanOrEqual(opts.CJ_CONTR,0.8)} = 0.12
    opts.CJ_GAMMA (1,1) double {mustBeGreaterThanOrEqual(opts.CJ_GAMMA,0), mustBeLessThanOrEqual(opts.CJ_GAMMA,0.8)} = 0.10
    opts.CJ_SAT (1,1) double {mustBeGreaterThanOrEqual(opts.CJ_SAT,0), mustBeLessThanOrEqual(opts.CJ_SAT,0.8)} = 0.08
    opts.CJ_HUE (1,1) double {mustBeGreaterThanOrEqual(opts.CJ_HUE,0), mustBeLessThanOrEqual(opts.CJ_HUE,0.2)} = 0.02

    % image training (RTX 8GB 기준 보수 기본값)
    opts.MB_IMAGE (1,1) double {mustBeGreaterThanOrEqual(opts.MB_IMAGE,4)} = 16
    opts.EPOCHS_HEAD (1,1) double {mustBeGreaterThanOrEqual(opts.EPOCHS_HEAD,1)} = 3
    opts.LR_HEAD (1,1) double {mustBePositive} = 1e-3
    opts.EPOCHS_FINE (1,1) double {mustBeGreaterThanOrEqual(opts.EPOCHS_FINE,0)} = 2
    opts.LR_FINE (1,1) double {mustBePositive} = 1e-4
    opts.UNFREEZE_TOP_N (1,1) double {mustBeGreaterThanOrEqual(opts.UNFREEZE_TOP_N,0)} = 20

    % fusion
    opts.USE_META_FUSION (1,1) logical = true
    opts.MB_FUSION (1,1) double {mustBeGreaterThanOrEqual(opts.MB_FUSION,32)} = 256
    opts.EPOCHS_FUSION (1,1) double {mustBeGreaterThanOrEqual(opts.EPOCHS_FUSION,1)} = 8
    opts.LR_FUSION (1,1) double {mustBePositive} = 5e-4

    % meta columns
    opts.META_NUM_COLS {mustBeStringCellstr} = ["ISO","lux","shutter","fstop","humidity"]
    opts.META_CAT_COLS {mustBeStringCellstr} = ["humidity_state","rock_type1","rock_type2"]

    % output
    opts.SAVE_LIGHT_CSV (1,1) logical = true
    opts.MAX_ERROR_ROWS (1,1) double {mustBeGreaterThanOrEqual(opts.MAX_ERROR_ROWS,50)} = 500
    opts.JSON_FIELD_SCAN (1,1) logical = true
    opts.MAX_JSON_FIELD_ROWS (1,1) double {mustBeGreaterThanOrEqual(opts.MAX_JSON_FIELD_ROWS,200)} = 2000

    % UI
    opts.SHOW_TRAIN_PLOTS (1,1) logical = true
end

clc;

rng(opts.RNG_SEED);

DEFAULT_OUTROOT = defaultOutRoot_local();

imgRoots  = normalizeRoots_local(imgRoots);
jsonRoots = normalizeRoots_local(jsonRoots);
outRoot   = string(outRoot);

% outRoot 폴더 선택/기본값
if strlength(outRoot)==0
    if isfolder(DEFAULT_OUTROOT)
        outRoot = DEFAULT_OUTROOT;
    else
        outRoot = pickFolder_local("결과(results) 폴더를 선택하세요.");
        if strlength(outRoot)==0
            outRoot = fullfile(pwd, "results");
        end
    end
end
if ~isfolder(outRoot), mkdir(char(outRoot)); end

%% ===================== 2) Run folder 구조 생성 =====================
runStamp = string(datetime("now","Format","yyyyMMdd_HHmmss"));
runTag   = string(opts.RUN_TAG);
runDir   = fullfile(char(outRoot), char(runStamp + "_" + runTag));

dirCkpt    = fullfile(runDir, "ckpt");
dirLogs    = fullfile(runDir, "logs");
dirModels  = fullfile(runDir, "models");
dirPlots   = fullfile(runDir, "plots");
dirReports = fullfile(runDir, "reports");

mk_local(dirCkpt); mk_local(dirLogs); mk_local(dirModels); mk_local(dirPlots); mk_local(dirReports);

% diary 로그
try
    diary(fullfile(dirLogs, "run.log"));
    diary on;
catch
end

cfg = struct();
cfg.imageSize     = opts.IMAGE_SIZE;
cfg.execEnv       = resolveExecEnv_local(opts.EXEC_ENV);
cfg.maxErrorRows  = opts.MAX_ERROR_ROWS;
cfg.saveLightCsv  = opts.SAVE_LIGHT_CSV;
cfg.showPlots     = opts.SHOW_TRAIN_PLOTS;

cfg.badImgCsv     = fullfile(dirLogs, "BAD_IMAGES_read_fail.csv");
cfg.badJsonCsv    = fullfile(dirLogs, "BAD_JSON_decode_fail.csv");
cfg.jsonFieldCsv  = fullfile(dirLogs, "JSON_FIELDS_summary.csv");

cfg.doColorJitter = opts.DO_COLOR_JITTER;
cfg.cjBright = opts.CJ_BRIGHT;
cfg.cjContr  = opts.CJ_CONTR;
cfg.cjGamma  = opts.CJ_GAMMA;
cfg.cjSat    = opts.CJ_SAT;
cfg.cjHue    = opts.CJ_HUE;

cfg.augRot   = opts.AUG_ROT;
cfg.augTrans = opts.AUG_TRANS;
cfg.augScale = opts.AUG_SCALE;
cfg.augShear = opts.AUG_SHEAR;

cfg.mbImg    = opts.MB_IMAGE;
cfg.mbFusion = opts.MB_FUSION;

% 산출물 경로
statsCsv = fullfile(dirReports, "INVENTORY_D1D5_image_json.csv");
outXlsx  = fullfile(dirReports, "REPORT_resnet18_d1d5_light.xlsx");

fprintf("[Info] ExecutionEnvironment = %s\n", cfg.execEnv);
fprintf("[Info] runDir = %s\n", runDir);
fprintf("[Info] imgRoots:\n  %s\n", strjoin(imgRoots, newline+"  "));
fprintf("[Info] jsonRoots:\n  %s\n", strjoin(jsonRoots, newline+"  "));
fprintf("[Info] reports:\n  %s\n", dirReports);

%% ===================== 3) Collect image files =====================
imgFiles = collect_files_local(imgRoots, string(opts.IMG_EXT), opts.RECURSIVE);
if isfinite(opts.MAX_IMAGES)
    imgFiles = imgFiles(1:min(numel(imgFiles), opts.MAX_IMAGES));
end

nFiles = numel(imgFiles);
if nFiles==0
    error("이미지 파일을 찾지 못했습니다. imgRoots=%s", strjoin(imgRoots," | "));
end
fprintf("[Info] Images found: %d\n", nFiles);

hasJson = (numel(jsonRoots)>0) && any(strlength(jsonRoots)>0) && any(isfolder(jsonRoots));
jsonMap = containers.Map('KeyType','char','ValueType','char'); % key -> fullpath

if hasJson
    jfiles = collect_files_local(jsonRoots, ".json", true);
    fprintf("[Info] JSON found: %d\n", numel(jfiles));

    % base-name index
    for i=1:numel(jfiles)
        jf = jfiles(i);
        [~,jb,~] = fileparts(jf);
        key = char(string(jb));
        if ~isKey(jsonMap, key)
            jsonMap(key) = char(jf);
        end
    end

    % object_id index (옵션, 대용량이면 느릴 수 있음)
    if opts.INDEX_OBJECT_ID
        for i=1:numel(jfiles)
            jf = jfiles(i);
            try
                s = jsondecode(fileread(char(jf)));
                oid = getStrFlex_local(s, "object_id");
                if strlength(oid)>0
                    k = char(oid);
                    if ~isKey(jsonMap, k)
                        jsonMap(k) = char(jf);
                    end
                end
            catch ME
                logBadJson_local(jf, ME, cfg);
            end
        end
    end
else
    fprintf("[Info] jsonRoots: (none)\n");
end

%% ===================== 5) Build inventory table =====================
chunkBuild = opts.CHUNK_BUILD;
nChunks = ceil(nFiles / chunkBuild);

ImageFile = strings(nFiles,1);
JsonFile  = strings(nFiles,1);
object_id = strings(nFiles,1);
rw_label  = strings(nFiles,1);

% meta columns
metaNumCols = string(opts.META_NUM_COLS);
metaCatCols = string(opts.META_CAT_COLS);

% numeric
ISO      = nan(nFiles,1);
lux      = nan(nFiles,1);
shutter  = nan(nFiles,1);
fstop    = nan(nFiles,1);
humidity = nan(nFiles,1);

% categorical / strings
humidity_state = strings(nFiles,1);
rock_type1 = strings(nFiles,1);
rock_type2 = strings(nFiles,1);

% JSON 필드 스캔(요약용)
fieldStat = struct();
fieldStat.mapCount = containers.Map('KeyType','char','ValueType','double');
fieldStat.mapType  = containers.Map('KeyType','char','ValueType','char');
fieldStat.mapEx    = containers.Map('KeyType','char','ValueType','char');

for c=1:nChunks
    i1 = (c-1)*chunkBuild + 1;
    i2 = min(c*chunkBuild, nFiles);
    fprintf("[Build %d/%d] %d-%d\n", c, nChunks, i1, i2);

    for k=i1:i2
        f = imgFiles(k);
        ImageFile(k) = f;

        [~,bn,~] = fileparts(f);

        % --- find JSON ---
        jp = "";
        if hasJson
            keys = build_key_candidates_local(string(bn));
            for t=1:numel(keys)
                kk = char(keys(t));
                if isKey(jsonMap, kk)
                    jp = string(jsonMap(kk));
                    break;
                end
            end
        end
        JsonFile(k) = jp;

        % --- decode JSON ---
        s = struct();
        if strlength(jp)>0 && isfile(jp)
            try
                s = jsondecode(fileread(char(jp)));
            catch ME
                logBadJson_local(jp, ME, cfg);
                s = struct();
            end
        end

        % JSON field scan (optional)
        if opts.JSON_FIELD_SCAN && isstruct(s) && ~isempty(fieldnames(s))
            try
                fieldStat = scanJsonFields_local(s, fieldStat, opts.MAX_JSON_FIELD_ROWS);
            catch
            end
        end

        % object_id
        if isstruct(s) && isfield(s,"object_id")
            object_id(k) = stringify_any_local(s.object_id);
        else
            object_id(k) = "";
        end

        % label: JSON 우선(rw/rw_grade 등) -> 파일명 fallback
        g = "";
        if isstruct(s) && ~isempty(fieldnames(s))
            g = extract_rw_grade_from_json_local(s);
        end
        if strlength(g)==0
            g = parse_grade_from_filename_local(string(bn));
        end
        rw_label(k) = normalize_grade_one_local(g);

        % meta fill (요청 키들 유연 탐색)
        if isstruct(s) && ~isempty(fieldnames(s))
            ISO(k)   = getNumFlexDeep_local(s, ["ISO","iso"]);
            lux(k)   = getNumFlexDeep_local(s, ["lux","illuminance","illumination"]);
            fstop(k) = getNumFlexDeep_local(s, ["f-stop","f_stop","fstop","aperture"]);

            shs        = getStrFlexDeep_local(s, ["shutter_speed","shutter","exposure_time","exposure"]);
            shutter(k) = parseShutter_local(shs);
            if ~isfinite(shutter(k))
                shutter(k) = getNumFlexDeep_local(s, ["shutter_speed","shutter","exposure_time"]);
            end

            % humidity: 숫자 or 문자열("건조") 모두 지원
            [hnum, hst] = parseHumidity_any_local(s);
            humidity(k) = hnum;
            humidity_state(k) = hst;

            rock_type1(k) = getStrFlexDeep_local(s, ["rock_type1","rock_type"]);
            rock_type2(k) = getStrFlexDeep_local(s, "rock_type2");
        end
    end
end

% inventory table
T = table(ImageFile, JsonFile, object_id, rw_label, ...
    ISO, lux, shutter, fstop, humidity, humidity_state, rock_type1, rock_type2);

% 라벨 없는 행 제거
hasLab = strlength(T.rw_label)>0;
T = T(hasLab,:);
fprintf("[Info] Labeled images (D1~D5) = %d / %d\n", height(T), nFiles);

% 저장
try
    writetable(T, statsCsv);
    fprintf("[Saved] %s\n", statsCsv);
catch ME
    warnME_local(ME, "Inventory CSV 저장 실패. ");
end

% JSON 필드 요약 저장
if opts.JSON_FIELD_SCAN
    try
        writeJsonFieldSummary_local(fieldStat, cfg.jsonFieldCsv);
        fprintf("[Saved] %s\n", cfg.jsonFieldCsv);
    catch ME
        warnME_local(ME, "JSON_FIELDS_summary 저장 실패. ");
    end
end

% 클래스 정의
clsOrderStr = ["D1","D2","D3","D4","D5"];
clsOrderCat = categorical(clsOrderStr, clsOrderStr);
Yall = categorical(T.rw_label, clsOrderStr);

%% ===================== 6) Stratified split (object_id 그룹 고려 옵션) =====================
if opts.GROUP_BY_OBJECT_ID && any(strlength(T.object_id)>0)
    [idxTr, idxVa, idxTe] = splitStratifiedByGroup_local(Yall, T.object_id, opts.TRAIN_RATIO, opts.VAL_RATIO, opts.TEST_RATIO, opts.RNG_SEED);
else
    [idxTr, idxVa, idxTe] = splitStratified_local(Yall, opts.TRAIN_RATIO, opts.VAL_RATIO, opts.TEST_RATIO, opts.RNG_SEED);
end

if isempty(idxTe)
    idxTe = idxVa;
    idxVa = idxTr(1:min(1000, numel(idxTr)));
end

Ttr = T(idxTr,:); Ytr = Yall(idxTr);
Tva = T(idxVa,:); Yva = Yall(idxVa);
Tte = T(idxTe,:); Yte = Yall(idxTe);

fprintf("[Split] Train=%d, Val=%d, Test=%d\n", numel(idxTr), numel(idxVa), numel(idxTe));

%% ===================== 7) Train ResNet-18 =====================
% (주의) resnet18()은 지원 패키지 설치 필요:
%   Deep Learning Toolbox Model for ResNet-18 Network
net0 = resnet18();
lgraph = layerGraph(net0);
lgraph = replaceFor5Class_local(lgraph, clsOrderCat);

% checkpoint dirs
ckptResDir = fullfile(dirCkpt, "resnet18");
ckptFusDir = fullfile(dirCkpt, "fusion");
mk_local(ckptResDir); mk_local(ckptFusDir);

% stage-1: head only
lgraph1 = freezeAllButHead_local(lgraph);

dsTr_img = makeAugDs_local(Ttr.ImageFile, Ytr, cfg.imageSize, opts.DO_AUG, cfg, true);
dsVa_img = makeAugDs_local(Tva.ImageFile, Yva, cfg.imageSize, false,     cfg, false);

opts1 = safeTrainingOptions_local("sgdm", cfg, ...
    "InitialLearnRate", opts.LR_HEAD, ...
    "MaxEpochs", opts.EPOCHS_HEAD, ...
    "MiniBatchSize", opts.MB_IMAGE, ...
    "ValidationData", dsVa_img, ...
    "CheckpointPath", ckptResDir, ...
    "OutputFcn", @(info)trainingOutputFcn_local(info, fullfile(dirLogs,"train_resnet18_head.mat"), fullfile(dirPlots,"train_resnet18_head.png")));

fprintf("[Train] ResNet18 head-only...\n");
net1 = trainNetwork(dsTr_img, lgraph1, opts1);

% stage-2: fine-tune top-N
netImg = net1;
if opts.EPOCHS_FINE > 0 && opts.UNFREEZE_TOP_N > 0
    lgraph2 = layerGraph(net1);
    lgraph2 = unfreezeTopForFinetune_local(lgraph2, opts.UNFREEZE_TOP_N);

    opts2 = safeTrainingOptions_local("sgdm", cfg, ...
        "InitialLearnRate", opts.LR_FINE, ...
        "MaxEpochs", opts.EPOCHS_FINE, ...
        "MiniBatchSize", opts.MB_IMAGE, ...
        "ValidationData", dsVa_img, ...
        "CheckpointPath", ckptResDir, ...
        "OutputFcn", @(info)trainingOutputFcn_local(info, fullfile(dirLogs,"train_resnet18_finetune.mat"), fullfile(dirPlots,"train_resnet18_finetune.png")));

    fprintf("[Train] ResNet18 fine-tune top-%d...\n", opts.UNFREEZE_TOP_N);
    netImg = trainNetwork(dsTr_img, lgraph2, opts2);
end

% save image model
try
    save(fullfile(dirModels, "model_resnet18_image_only.mat"), "netImg", "opts", "-v7.3");
catch ME
    warnME_local(ME, "model_resnet18_image_only 저장 실패. ");
end

%% ===================== 8) Evaluate image-only =====================
dsTe_img = makeAugDs_local(Tte.ImageFile, Yte, cfg.imageSize, false, cfg, false);
metrics_img = evalNetLite_local("IMAGE_ONLY", cfg, netImg, dsTe_img, Yte, Tte, clsOrderStr, dirReports, dirPlots);

%% ===================== 9) Meta fusion (image features + JSON meta) =====================
metrics_fusion = struct("Accuracy",NaN,"MacroF1",NaN);

if opts.USE_META_FUSION
    featLayer = pickFeatLayer_local(netImg);
    fprintf("[Info] Feature layer = %s\n", featLayer);

    Xtr_img = activationsForFiles_local(netImg, Ttr.ImageFile, cfg, featLayer, opts.MB_IMAGE);
    Xva_img = activationsForFiles_local(netImg, Tva.ImageFile, cfg, featLayer, opts.MB_IMAGE);
    Xte_img = activationsForFiles_local(netImg, Tte.ImageFile, cfg, featLayer, opts.MB_IMAGE);

    % meta encoding (FIT/APPLY: 변환 후 공간 일관)
    [Xtr_meta, enc] = metaEncode_fit_local(Ttr, metaNumCols, metaCatCols);
    Xva_meta = metaEncode_apply_local(Tva, enc);
    Xte_meta = metaEncode_apply_local(Tte, enc);

    Xtr = single([single(Xtr_img) single(Xtr_meta)]);
    Xva = single([single(Xva_img) single(Xva_meta)]);
    Xte = single([single(Xte_img) single(Xte_meta)]);

    numIn  = size(Xtr,2);
    nClass = numel(clsOrderStr);

    layersF = [
        featureInputLayer(numIn, "Name","in")
        fullyConnectedLayer(512, "Name","fc1")
        reluLayer("Name","relu1")
        dropoutLayer(0.3, "Name","drop1")
        fullyConnectedLayer(128, "Name","fc2")
        reluLayer("Name","relu2")
        dropoutLayer(0.2, "Name","drop2")
        fullyConnectedLayer(nClass, "Name","fc_out")
        softmaxLayer("Name","softmax")
        classificationLayer("Name","cls", "Classes", clsOrderCat)
    ];

    dsTr = combine(arrayDatastore(Xtr, "IterationDimension",1), arrayDatastore(Ytr, "IterationDimension",1));
    dsVa = combine(arrayDatastore(Xva, "IterationDimension",1), arrayDatastore(Yva, "IterationDimension",1));

    optsF = safeTrainingOptions_local("adam", cfg, ...
        "InitialLearnRate", opts.LR_FUSION, ...
        "MaxEpochs", opts.EPOCHS_FUSION, ...
        "MiniBatchSize", opts.MB_FUSION, ...
        "ValidationData", dsVa, ...
        "CheckpointPath", ckptFusDir, ...
        "OutputFcn", @(info)trainingOutputFcn_local(info, fullfile(dirLogs,"train_fusion_mlp.mat"), fullfile(dirPlots,"train_fusion_mlp.png")));

    fprintf("[Train] Fusion MLP...\n");
    netFusion = trainNetwork(dsTr, layersF, optsF);

    try
        save(fullfile(dirModels, "model_fusion_mlp.mat"), "netFusion", "enc", "featLayer", "opts", "-v7.3");
    catch ME
        warnME_local(ME, "model_fusion_mlp 저장 실패. ");
    end

    dsTe = combine(arrayDatastore(Xte, "IterationDimension",1), arrayDatastore(Yte, "IterationDimension",1));
    metrics_fusion = evalNetLite_local("FUSION_MLP", cfg, netFusion, dsTe, Yte, Tte, clsOrderStr, dirReports, dirPlots);
end

%% ===================== 10) Write ONE summary excel =====================
try
    sumT = table();
    sumT.Model    = ["IMAGE_ONLY"; "FUSION_MLP"];
    sumT.Accuracy = [metrics_img.Accuracy; metrics_fusion.Accuracy];
    sumT.MacroF1  = [metrics_img.MacroF1;  metrics_fusion.MacroF1];

    writetable(sumT, outXlsx, "Sheet","Summary", "WriteMode","overwritesheet", "UseExcel",false);
    fprintf("[Saved] %s\n", outXlsx);
catch ME
    warnME_local(ME, "Summary Excel 저장 실패. ");
end

fprintf("[Done] statsCsv=%s\n", statsCsv);
fprintf("[Done] outXlsx=%s\n", outXlsx);

try diary off; catch, end
end

%% =====================================================================
%% helpers: defaults + validation (R2025a arguments block)
%% =====================================================================
function roots = defaultImgRoots_local()
roots = [
    "C:\\Users\\ROCKENG\\Desktop\\코랩 머신러닝\\data\\images-igneous rock\\TS_1, 기반암 암종 분류 데이터_1. 화성암_1"
    "C:\\Users\\ROCKENG\\Desktop\\코랩 머신러닝\\data\\images-igneous rock\\TS_1, 기반암 암종 분류 데이터_1. 화성암_2"
    "C:\\Users\\ROCKENG\\Desktop\\코랩 머신러닝\\data\\images-igneous rock\\VS_1. 기반암 암종 분류 데이터_1. 화성암"
];
end

function roots = defaultJsonRoots_local()
roots = [
    "C:\\Users\\ROCKENG\\Desktop\\코랩 머신러닝\\data\\json-igneous rock\\TL_1. 기반암 암종 분류 데이터_1. 화성암"
    "C:\\Users\\ROCKENG\\Desktop\\코랩 머신러닝\\data\\json-igneous rock\\VL_1. 기반암 암종 분류 데이터_1. 화성암"
];
end

function outRoot = defaultOutRoot_local()
outRoot = "C:\\Users\\ROCKENG\\Desktop\\코랩 머신러닝\\results";
end

function mustBeTextLikeOrEmpty(x)
if ~(isstring(x) || ischar(x) || iscellstr(x) || isempty(x))
    error("resnet18_d1d5:InvalidText", "텍스트(문자열) 또는 빈 값을 입력하세요.");
end
end

function mustBeStringCellstr(x)
if ~(isstring(x) || iscellstr(x) || ischar(x))
    error("resnet18_d1d5:InvalidStringArray", "string/cellstr/char 타입이 필요합니다.");
end
end

%% =====================================================================
%% helpers: roots normalize + folder picker
%% =====================================================================
function roots = normalizeRoots_local(x)
if isempty(x)
    roots = strings(0,1);
    return;
end
if iscell(x), x = string(x); end
x = string(x);
if isscalar(x) && (contains(x,"|") || contains(x,";"))
    if contains(x,"|"), parts = split(x,"|"); else, parts = split(x,";"); end
    x = parts;
end
x = x(:);
x = x(strlength(x)>0);
roots = x;
end

function folder = pickFolder_local(prompt)
folder = "";
try
    if usejava('desktop')
        d = uigetdir(pwd, prompt);
        if ischar(d) && d~=0
            folder = string(d);
        end
    end
catch
    folder = "";
end
end

function mk_local(d)
if ~exist(d,'dir'); mkdir(d); end
end

%% =====================================================================
%% helpers: exec env
%% =====================================================================
function env = resolveExecEnv_local(req)
req = lower(string(req));
if req=="cpu", env="cpu"; return; end
if req=="gpu", env="gpu"; return; end
try
    if gpuDeviceCount("available") > 0
        env = "gpu";
    else
        env = "cpu";
    end
catch
    env = "cpu";
end
end

%% =====================================================================
%% helpers: file collection
%% =====================================================================
function files = collect_files_local(roots, exts, recursive)
roots = string(roots);
exts  = string(exts);

allCell = cell(0,1);
cap = 0; cnt = 0;

for r=1:numel(roots)
    root = roots(r);
    if ~isfolder(root), continue; end

    for e=1:numel(exts)
        ext = exts(e);
        if strlength(ext)==0, continue; end
        if ~startsWith(ext,"."), ext = "." + ext; end

        if recursive
            D = dir(fullfile(char(root), "**", "*" + char(ext)));
        else
            D = dir(fullfile(char(root), "*" + char(ext)));
        end
        if isempty(D), continue; end

        need = numel(D);
        if cnt + need > cap
            capNew = max(cnt + need, max(1024, 2*cap));
            allCell(cap+1:capNew,1) = {[]};
            cap = capNew;
        end

        for i=1:numel(D)
            if D(i).isdir, continue; end
            cnt = cnt + 1;
            allCell{cnt,1} = fullfile(D(i).folder, D(i).name);
        end
    end
end

if cnt==0
    files = strings(0,1);
    return;
end

files = string(allCell(1:cnt));
files = unique(files, "stable");
end

%% =====================================================================
%% helpers: JSON key candidates
%% =====================================================================
function keys = build_key_candidates_local(baseName)
b = string(baseName);
keys = strings(0,1);
keys(end+1) = b;

k2 = regexprep(b, "[-_](D|W)[-_]?\d+[-_]\d+$", "");
if strlength(k2)>0 && k2~=b, keys(end+1)=k2; end

k3 = regexprep(b, "[-_](D|W)[-_]?\d+$", "");
if strlength(k3)>0 && k3~=b, keys(end+1)=k3; end

k4 = regexprep(b, "(-d-.*)$", "");
if strlength(k4)>0 && k4~=b, keys(end+1)=k4; end

keys = unique(keys,'stable');
end

%% =====================================================================
%% helpers: grade parsing
%% =====================================================================
function g = extract_rw_grade_from_json_local(s)
g = "";
try
    cand = ["rw_grade","rw","weathering","weathering_grade","wd_grade","WD","wd"];
    for k=1:numel(cand)
        key = cand(k);

        if isstruct(s) && isfield(s, key)
            g = normalize_grade_one_local(stringify_any_local(s.(key)));
            if strlength(g)>0, return; end
        end

        if isstruct(s)
            fn = fieldnames(s);
            for j=1:numel(fn)
                v = s.(fn{j});
                if isstruct(v) && isfield(v, key)
                    g = normalize_grade_one_local(stringify_any_local(v.(key)));
                    if strlength(g)>0, return; end
                end
            end
        end
    end
catch
    g = "";
end
end

function g = parse_grade_from_filename_local(bn)
g = "";
tok = regexp(char(string(bn)), '[-_](D|W)[-_]?(\d+)', 'tokens','once');
if ~isempty(tok)
    g = string(tok{1}) + string(tok{2});
end
g = normalize_grade_one_local(g);
end

function g = normalize_grade_one_local(gin)
g = string(gin);
g = strtrim(upper(g));
g = replace(g," ","");
g = erase(g,'"'); g = erase(g,"'");

if strlength(g)==0, g=""; return; end
if startsWith(g,"WD"), g="D"+extractAfter(g,2); end

% 범위 표기 지원: D1~2 / D1-2 / 1~2 등
if contains(g,"~") || contains(g,"-")
    nums = regexp(char(g), '\d+', 'match');
    if numel(nums)>=2
        a = str2double(nums{1});
        b = str2double(nums{2});
        if isfinite(a) && isfinite(b)
            m = round((a+b)/2);
            g = "D" + string(m);
        end
    end
end

tok = regexp(char(g), '(D|W)[-_]?(\d+)', 'tokens','once');
if ~isempty(tok)
    g = string(tok{1}) + string(tok{2});
else
    tok2 = regexp(char(g), '\d+','match','once');
    if ~isempty(tok2), g="D"+string(tok2); else, g=""; end
end

if startsWith(g,"W"), g="D"+extractAfter(g,1); end
if ~any(g==["D1","D2","D3","D4","D5"]), g=""; end
end

function s = stringify_any_local(x)
try
    if isstring(x) || ischar(x)
        s = string(x);
    elseif isnumeric(x) || islogical(x)
        if isscalar(x), s = string(x); else, s = string(x(1)); end
    elseif iscell(x)
        if isempty(x), s = ""; else, s = stringify_any_local(x{1}); end
    else
        s = string(x);
    end
catch
    s = "";
end
end

%% =====================================================================
%% helpers: flexible getters (shallow)
%% =====================================================================
function v = getStrFlex_local(s, key)
v = "";
if ~isstruct(s); return; end
cands = string(key);
cands(end+1) = matlab.lang.makeValidName(char(key));
cands(end+1) = replace(string(key),"-","_");
cands(end+1) = matlab.lang.makeValidName(char(replace(string(key),"-","_")));
for kk = cands
    k = char(kk);
    if isfield(s,k)
        try
            v = string(s.(k));
            v = strtrim(v);
            return;
        catch
        end
    end
end
end

function v = getNumFlex_local(s, key)
v = NaN;
if ~isstruct(s); return; end
cands = string(key);
cands(end+1) = matlab.lang.makeValidName(char(key));
cands(end+1) = replace(string(key),"-","_");
cands(end+1) = matlab.lang.makeValidName(char(replace(string(key),"-","_")));
for kk = cands
    k = char(kk);
    if isfield(s,k)
        try
            x = s.(k);
            if isempty(x)
                v = NaN; return;
            end
            if ischar(x) || isstring(x)
                xs = upper(strtrim(string(x)));
                if xs=="" || xs=="NA"
                    v = NaN; return;
                end
                v = str2double(xs);
            else
                v = double(x);
            end
            if ~isfinite(v); v=NaN; end
            return;
        catch
        end
    end
end
end

%% =====================================================================
%% helpers: flexible getters (deep search in nested structs)
%% =====================================================================
function v = getNumFlexDeep_local(s, keys)
v = NaN;
keys = string(keys);
for i=1:numel(keys)
    v = getNumFlex_local(s, keys(i));
    if isfinite(v), return; end
end
if ~isstruct(s), return; end
fn = fieldnames(s);
for j=1:numel(fn)
    vv = s.(fn{j});
    if isstruct(vv)
        for i=1:numel(keys)
            v = getNumFlex_local(vv, keys(i));
            if isfinite(v), return; end
        end
    end
end
end

function v = getStrFlexDeep_local(s, keys)
v = "";
keys = string(keys);
for i=1:numel(keys)
    v = getStrFlex_local(s, keys(i));
    if strlength(v)>0, return; end
end
if ~isstruct(s), return; end
fn = fieldnames(s);
for j=1:numel(fn)
    vv = s.(fn{j});
    if isstruct(vv)
        for i=1:numel(keys)
            v = getStrFlex_local(vv, keys(i));
            if strlength(v)>0, return; end
        end
    end
end
end

function t = parseShutter_local(s)
s = strtrim(string(s));
if s=="" || upper(s)=="NA"; t=NaN; return; end
if contains(s,"/")
    sp = split(s,"/");
    t = str2double(sp(1)) / str2double(sp(2));
else
    t = str2double(s);
end
if ~isfinite(t); t=NaN; end
end

function [hnum, hst] = parseHumidity_any_local(s)
% humidity가 숫자/문자/중첩 struct 어떤 형태여도 처리
hnum = NaN; hst = "";
try
    % 1) 숫자 우선 탐색
    hn = getNumFlexDeep_local(s, ["humidity","humid","rh"]);
    if isfinite(hn)
        hnum = max(min(hn,100),0);
        hst = "";
        return;
    end

    % 2) 문자열 탐색
    hs = getStrFlexDeep_local(s, ["humidity","humid"]);
    hs = strtrim(string(hs));
    if hs==""; return; end
    hst = hs;

    % "45%" 같은 형태
    nums = regexp(char(hs), '\d+(\.\d+)?', 'match', 'once');
    if ~isempty(nums)
        v = str2double(nums);
        if isfinite(v)
            hnum = max(min(v,100),0);
            return;
        end
    end

    % 한글/영문 상태 매핑
    key = lower(hs);
    if contains(key,"건조") || contains(key,"dry")
        hnum = 20;
    elseif contains(key,"보통") || contains(key,"normal") || contains(key,"moderate")
        hnum = 50;
    elseif contains(key,"습함") || contains(key,"humid")
        hnum = 70;
    elseif contains(key,"습윤") || contains(key,"damp") || contains(key,"wet")
        hnum = 85;
    elseif contains(key,"젖") || contains(key,"soaked")
        hnum = 95;
    else
        hnum = NaN;
    end
catch
end
end

%% =====================================================================
%% helpers: stratified split
%% =====================================================================
function [idxTr, idxVa, idxTe] = splitStratified_local(Y, trR, vaR, teR, seed)
if abs((trR+vaR+teR) - 1) > 1e-6
    error("Train/Val/Test 비율 합이 1이 아닙니다.");
end

rng(seed);
Y = categorical(Y);
cats = categories(Y);

maskTr = false(numel(Y),1);
maskVa = false(numel(Y),1);
maskTe = false(numel(Y),1);

for c=1:numel(cats)
    ic = find(Y==cats{c});
    n = numel(ic);
    if n < 5
        maskTr(ic) = true;
        continue;
    end

    ic = ic(randperm(n));

    nTr = max(1, floor(n*trR));
    nVa = max(1, floor(n*vaR));
    nTe = n - nTr - nVa;

    if nTe < 1
        nTe = 1;
        if nVa > 1
            nVa = nVa - 1;
        else
            nTr = max(1, nTr - 1);
        end
    end

    tr = ic(1:nTr);
    va = ic(nTr+1 : nTr+nVa);
    te = ic(nTr+nVa+1 : nTr+nVa+nTe);

    maskTr(tr) = true;
    maskVa(va) = true;
    maskTe(te) = true;
end

idxTr = find(maskTr);
idxVa = find(maskVa);
idxTe = find(maskTe);
end

function [idxTr, idxVa, idxTe] = splitStratifiedByGroup_local(Y, groupId, trR, vaR, teR, seed)
% (FIX) 빈 groupId 채움 로직에서 차원 불일치 방지
if abs((trR+vaR+teR) - 1) > 1e-6
    error("Train/Val/Test 비율 합이 1이 아닙니다.");
end
rng(seed);

groupId = string(groupId(:));
idx0 = (strlength(groupId)==0);
if any(idx0)
    groupId(idx0) = "NOID_" + string(find(idx0));   % <-- FIX
end

u = unique(groupId, "stable");

gLab = strings(numel(u),1);
for i=1:numel(u)
    idx = groupId==u(i);
    yy = string(Y(idx));
    yy = yy(strlength(yy)>0);
    if isempty(yy)
        gLab(i) = "";
    else
        gl = mode(categorical(yy));
        gLab(i) = string(gl);
    end
end

gY = categorical(gLab);
[giTr, giVa, giTe] = splitStratified_local(gY, trR, vaR, teR, seed);

trG = u(giTr);
vaG = u(giVa);
teG = u(giTe);

idxTr = find(ismember(groupId, trG));
idxVa = find(ismember(groupId, vaG));
idxTe = find(ismember(groupId, teG));
end

%% =====================================================================
%% helpers: image ds + augmentation (Robust ReadFcn)
%% =====================================================================
function ds = makeAugDs_local(imageFiles, Ycat, imageSize, doAug, cfg, isTrain)
imds = imageDatastore(cellstr(string(imageFiles)), ...
    "ReadFcn", @(f)readTo3chSingle_local(f, cfg, isTrain));
imds.Labels = categorical(string(Ycat));

if doAug
    aug = imageDataAugmenter( ...
        "RandXReflection", true, ...
        "RandRotation", cfg.augRot, ...
        "RandXTranslation", cfg.augTrans, ...
        "RandYTranslation", cfg.augTrans, ...
        "RandScale", cfg.augScale, ...
        "RandXShear", cfg.augShear, ...
        "RandYShear", cfg.augShear);
    ds = augmentedImageDatastore(imageSize, imds, "DataAugmentation", aug);
else
    ds = augmentedImageDatastore(imageSize, imds);
end
end

function I = readTo3chSingle_local(filename, cfg, isTrain)
h = 224; w = 224;
try
    if isfield(cfg,"imageSize") && numel(cfg.imageSize)>=2
        h = cfg.imageSize(1); w = cfg.imageSize(2);
    end
catch
end

try
    I = imread(filename);
catch ME
    I = zeros(h, w, 3, "uint8");
    logBadImage_local(filename, ME, cfg);
end

if ismatrix(I)
    I = repmat(I,1,1,3);
elseif ndims(I)==3 && size(I,3)==1
    I = repmat(I,1,1,3);
elseif ndims(I)==3 && size(I,3)>3
    I = I(:,:,1:3);
end

I = im2single(I);

if isTrain && isfield(cfg,"doColorJitter") && cfg.doColorJitter
    I = colorJitterRgb_local(I, cfg);
end
end

function I = colorJitterRgb_local(I, cfg)
if cfg.cjBright > 0
    b = (rand()*2 - 1) * cfg.cjBright;
    I = I + b;
end

if cfg.cjContr > 0
    c = 1 + (rand()*2 - 1) * cfg.cjContr;
    m = mean(I, [1 2], "omitnan");
    I = (I - m) * c + m;
end

if cfg.cjGamma > 0
    g = 1 + (rand()*2 - 1) * cfg.cjGamma;
    I = max(I,0);
    I = I .^ g;
end

if (cfg.cjHue > 0) || (cfg.cjSat > 0)
    hsv = rgb2hsv(I);
    if cfg.cjHue > 0
        dh = (rand()*2 - 1) * cfg.cjHue;
        hsv(:,:,1) = hsv(:,:,1) + dh;
        hsv(:,:,1) = hsv(:,:,1) - floor(hsv(:,:,1));
    end
    if cfg.cjSat > 0
        s = 1 + (rand()*2 - 1) * cfg.cjSat;
        hsv(:,:,2) = hsv(:,:,2) * s;
    end
    I = hsv2rgb(hsv);
end

I = min(max(I,0),1);
end

%% =====================================================================
%% helpers: layer graph edits (5-class) + freeze/unfreeze
%% =====================================================================
function lgraph = replaceFor5Class_local(lgraph, classesCat)
names = string({lgraph.Layers.Name});

fcName = "fc1000";
if ~any(names==fcName)
    idxFC = find(arrayfun(@(L)isa(L,"nnet.cnn.layer.FullyConnectedLayer"), lgraph.Layers), 1, "last");
    fcName = string(lgraph.Layers(idxFC).Name);
end

clsName = "ClassificationLayer_predictions";
if ~any(names==clsName)
    idxCL = find(arrayfun(@(L)isa(L,"nnet.cnn.layer.ClassificationLayer"), lgraph.Layers), 1, "last");
    clsName = string(lgraph.Layers(idxCL).Name);
end

probName = "prob";
if ~any(names==probName)
    idxSM = find(arrayfun(@(L)isa(L,"nnet.cnn.layer.SoftmaxLayer"), lgraph.Layers), 1, "last");
    probName = string(lgraph.Layers(idxSM).Name);
end

lgraph = replaceLayer(lgraph, fcName, fullyConnectedLayer(numel(categories(classesCat)), ...
    "Name","fc_d1d5","WeightLearnRateFactor",10,"BiasLearnRateFactor",10));
lgraph = replaceLayer(lgraph, probName, softmaxLayer("Name","softmax"));
lgraph = replaceLayer(lgraph, clsName, classificationLayer("Name","cls_d1d5","Classes",classesCat));
end

function lgraph2 = freezeAllButHead_local(lgraph)
layers = lgraph.Layers;
names  = string({layers.Name});

for i = 1:numel(layers)
    layers(i) = setLearnRateFactors_local(layers(i), 0);
end

headNames = ["fc_d1d5","softmax","cls_d1d5"];
for h = headNames
    idx = find(names==h,1);
    if ~isempty(idx)
        layers(idx) = setLearnRateFactors_local(layers(idx), 10);
    end
end

lgraph2 = rebuildLayerGraph_local(layers, lgraph.Connections);
end

function lgraph2 = unfreezeTopForFinetune_local(lgraph, topN)
layers = lgraph.Layers;
names  = string({layers.Name});
n = numel(layers);

idxTop = max(1, n-topN+1):n;

for i = 1:n
    if ismember(i, idxTop)
        layers(i) = setLearnRateFactors_local(layers(i), 1);
    else
        layers(i) = setLearnRateFactors_local(layers(i), 0);
    end
end

headNames = ["fc_d1d5","softmax","cls_d1d5"];
for h = headNames
    idx = find(names==h,1);
    if ~isempty(idx)
        layers(idx) = setLearnRateFactors_local(layers(idx), 10);
    end
end

lgraph2 = rebuildLayerGraph_local(layers, lgraph.Connections);
end

function L = setLearnRateFactors_local(L, v)
props = ["WeightLearnRateFactor","BiasLearnRateFactor","ScaleLearnRateFactor","OffsetLearnRateFactor"];
for p = props
    if isprop(L, p)
        try L.(p) = v; catch, end
    end
end
end

function lgraph = rebuildLayerGraph_local(layers, connections)
lgraph = layerGraph();
for i = 1:numel(layers)
    lgraph = addLayers(lgraph, layers(i));
end
for i = 1:height(connections)
    src = connections.Source(i);
    dst = connections.Destination(i);
    if iscell(src); src = src{1}; end
    if iscell(dst); dst = dst{1}; end
    lgraph = connectLayers(lgraph, string(src), string(dst));
end
end

%% =====================================================================
%% helpers: training options + outputFcn
%% =====================================================================
function opts = safeTrainingOptions_local(solverName, cfg, varargin)
p = inputParser();
p.KeepUnmatched = true;
addParameter(p, "InitialLearnRate", 1e-3);
addParameter(p, "MaxEpochs", 3);
addParameter(p, "MiniBatchSize", 32);
addParameter(p, "ValidationData", []);
addParameter(p, "CheckpointPath", "");
addParameter(p, "OutputFcn", []);
parse(p, varargin{:});
s = p.Results;

plotsOpt = "none";
if cfg.showPlots && usejava('desktop')
    plotsOpt = "training-progress";
end

baseArgs = {solverName, ...
    "ExecutionEnvironment", char(string(cfg.execEnv)), ...
    "InitialLearnRate", s.InitialLearnRate, ...
    "MaxEpochs", s.MaxEpochs, ...
    "MiniBatchSize", s.MiniBatchSize, ...
    "Shuffle","every-epoch", ...
    "ValidationData", s.ValidationData, ...
    "ValidationFrequency", 200, ...
    "Verbose", true, ...
    "Plots", plotsOpt};

try
    if strlength(string(s.CheckpointPath))>0
        opts = trainingOptions(baseArgs{:}, ...
            "CheckpointPath", char(string(s.CheckpointPath)), ...
            "ValidationPatience", 5, ...
            "OutputNetwork","best-validation-loss");
    else
        opts = trainingOptions(baseArgs{:}, ...
            "ValidationPatience", 5, ...
            "OutputNetwork","best-validation-loss");
    end
catch
    if strlength(string(s.CheckpointPath))>0
        opts = trainingOptions(baseArgs{:}, "CheckpointPath", char(string(s.CheckpointPath)));
    else
        opts = trainingOptions(baseArgs{:});
    end
end

try
    if ~isempty(s.OutputFcn)
        opts.OutputFcn = s.OutputFcn;
    end
catch
end
end

function stop = trainingOutputFcn_local(info, matPath, pngPath)
persistent STORE
stop = false;

if isempty(STORE)
    STORE = containers.Map('KeyType','char','ValueType','any');
end

k = char(string(matPath));

if info.State == "start"
    H = struct();
    H.Iteration = [];
    H.Epoch = [];
    H.TrainingLoss = [];
    H.TrainingAccuracy = [];
    H.ValidationLoss = [];
    H.ValidationAccuracy = [];
    STORE(k) = H;
    return;
end

if ~isKey(STORE, k)
    H = struct(); H.Iteration=[]; H.Epoch=[]; H.TrainingLoss=[]; H.TrainingAccuracy=[]; H.ValidationLoss=[]; H.ValidationAccuracy=[];
else
    H = STORE(k);
end

if info.State == "iteration"
    H.Iteration(end+1,1) = info.Iteration;
    H.Epoch(end+1,1) = info.Epoch;

    if isfield(info,"TrainingLoss") && ~isempty(info.TrainingLoss)
        H.TrainingLoss(end+1,1) = info.TrainingLoss;
    else
        H.TrainingLoss(end+1,1) = NaN;
    end
    if isfield(info,"TrainingAccuracy") && ~isempty(info.TrainingAccuracy)
        H.TrainingAccuracy(end+1,1) = info.TrainingAccuracy;
    else
        H.TrainingAccuracy(end+1,1) = NaN;
    end
    if isfield(info,"ValidationLoss") && ~isempty(info.ValidationLoss)
        H.ValidationLoss(end+1,1) = info.ValidationLoss;
    else
        H.ValidationLoss(end+1,1) = NaN;
    end
    if isfield(info,"ValidationAccuracy") && ~isempty(info.ValidationAccuracy)
        H.ValidationAccuracy(end+1,1) = info.ValidationAccuracy;
    else
        H.ValidationAccuracy(end+1,1) = NaN;
    end

    STORE(k) = H;
    return;
end

if info.State == "done"
    try
        H = STORE(k);
        save(matPath, "H", "-v7.3");
    catch
    end

    try
        H = STORE(k);
        fig = figure("Visible","off");
        tiledlayout(2,1);

        nexttile;
        plot(H.Iteration, H.TrainingLoss); hold on;
        plot(H.Iteration, H.ValidationLoss);
        grid on; xlabel("Iteration"); ylabel("Loss");
        legend("Train","Val");

        nexttile;
        plot(H.Iteration, H.TrainingAccuracy); hold on;
        plot(H.Iteration, H.ValidationAccuracy);
        grid on; xlabel("Iteration"); ylabel("Accuracy");
        legend("Train","Val");

        saveas(fig, pngPath);
        close(fig);
    catch
        try close(fig); catch, end
    end

    try
        remove(STORE, k);
    catch
    end
end
end

%% =====================================================================
%% helpers: features
%% =====================================================================
function featLayer = pickFeatLayer_local(net)
names = string({net.Layers.Name});
if any(names=="pool5"), featLayer="pool5"; return; end
idx = find(contains(lower(names),"pool") | contains(lower(names),"avg"), 1, "last");
featLayer = names(idx);
end

function feat = activationsForFiles_local(net, files, cfg, featLayer, mb)
imds = imageDatastore(cellstr(string(files)), "ReadFcn", @(f)readTo3chSingle_local(f, cfg, false));
ads  = augmentedImageDatastore(cfg.imageSize, imds);
try
    feat = activations(net, ads, featLayer, ...
        "ExecutionEnvironment", cfg.execEnv, ...
        "OutputAs","rows", ...
        "MiniBatchSize", mb);
catch ME
    warnME_local(ME, "activations 실패 -> CPU 재시도. ");
    feat = activations(net, ads, featLayer, ...
        "ExecutionEnvironment","cpu", ...
        "OutputAs","rows", ...
        "MiniBatchSize", mb);
end
feat = single(feat);
end

%% =====================================================================
%% helpers: meta encoding (FIT/APPLY)  [FIX: 변환 후 공간에서 결측 대치 일관]
%% =====================================================================
function [X, enc] = metaEncode_fit_local(T, numCols, catCols)
numCols = string(numCols);
catCols = string(catCols);

Xn = zeros(height(T), numel(numCols), "single");
fillT = zeros(1, numel(numCols)); % 변환 후 공간 fill

for i=1:numel(numCols)
    if ~ismember(numCols(i), string(T.Properties.VariableNames))
        vraw = nan(height(T),1);
    else
        vraw = double(T.(numCols(i)));
    end

    nm = lower(string(numCols(i)));
    vT = vraw;

    if nm=="iso"
        vT = log10(max(vraw,1));
    elseif nm=="lux"
        vT = log10(max(vraw,1));
    elseif nm=="shutter"
        vT = log10(max(vraw,1e-6));
    elseif nm=="humidity"
        vT = max(min(vraw,100),0);
    elseif nm=="color_temp"
        vT = log10(max(vraw,1));
    elseif nm=="focus_distance"
        vT = log10(max(vraw,1e-3));
    end

    medT = median(vT(isfinite(vT)));
    if ~isfinite(medT), medT = 0; end
    fillT(i) = medT;

    vT(~isfinite(vT)) = medT;
    Xn(:,i) = single(vT);
end

mu = mean(double(Xn),1);
sig = std(double(Xn),0,1);
sig(sig==0) = 1;

Zn = (double(Xn) - mu) ./ sig;
Zn(~isfinite(Zn)) = 0;
Zn = single(Zn);

Xc = [];
catInfo = struct();
for i=1:numel(catCols)
    if ~ismember(catCols(i), string(T.Properties.VariableNames))
        c = repmat("NA", height(T), 1);
    else
        c = string(T.(catCols(i)));
    end
    c(strlength(c)==0) = "NA";
    cc = categorical(c);
    cats = categories(cc);
    catInfo.(matlab.lang.makeValidName(char(catCols(i)))) = cats;
    Oh = onehotencode(cc, 2);
    Xc = [Xc single(Oh)]; %#ok<AGROW>
end

X = [Zn single(Xc)];

enc = struct();
enc.numCols  = numCols;
enc.catCols  = catCols;
enc.numMu    = mu;
enc.numSig   = sig;
enc.numFillT = fillT;
enc.catInfo  = catInfo;
end

function X = metaEncode_apply_local(T, enc)
numCols = enc.numCols;
catCols = enc.catCols;

Xn = zeros(height(T), numel(numCols), "single");

for i=1:numel(numCols)
    if ~ismember(numCols(i), string(T.Properties.VariableNames))
        vraw = nan(height(T),1);
    else
        vraw = double(T.(numCols(i)));
    end
    nm = lower(string(numCols(i)));
    vT = vraw;

    if nm=="iso"
        vT = log10(max(vraw,1));
    elseif nm=="lux"
        vT = log10(max(vraw,1));
    elseif nm=="shutter"
        vT = log10(max(vraw,1e-6));
    elseif nm=="humidity"
        vT = max(min(vraw,100),0);
    elseif nm=="color_temp"
        vT = log10(max(vraw,1));
    elseif nm=="focus_distance"
        vT = log10(max(vraw,1e-3));
    end

    vT(~isfinite(vT)) = enc.numFillT(i);
    Xn(:,i) = single(vT);
end

Zn = (double(Xn) - enc.numMu) ./ enc.numSig;
Zn(~isfinite(Zn)) = 0;
Zn = single(Zn);

Xc = [];
for i=1:numel(catCols)
    if ~ismember(catCols(i), string(T.Properties.VariableNames))
        c = repmat("NA", height(T), 1);
    else
        c = string(T.(catCols(i)));
    end
    c(strlength(c)==0) = "NA";

    fn = matlab.lang.makeValidName(char(catCols(i)));
    cats = enc.catInfo.(fn);

    % unseen category -> "NA"로 흡수(차원 유지)
    mask = ~ismember(c, string(cats));
    c(mask) = "NA";

    cc = categorical(c, cats);
    Oh = onehotencode(cc, 2);
    Xc = [Xc single(Oh)]; %#ok<AGROW>
end

X = [Zn single(Xc)];
end

%% =====================================================================
%% helpers: evaluation + reports/plots
%% =====================================================================
function metrics = evalNetLite_local(tag, cfg, net, dsX, Ytrue, Tinfo, classesStr, dirReports, dirPlots)

dsPred = dropResponseIfCombined_local(dsX);

mbEval = 128;
try
    if isa(dsX, "matlab.io.datastore.CombinedDatastore")
        mbEval = min(1024, cfg.mbFusion);
    else
        mbEval = min(256, cfg.mbImg);
    end
catch
end

try
    [pred, score] = classify(net, dsPred, "ExecutionEnvironment", cfg.execEnv, "MiniBatchSize", mbEval);
catch ME
    warnME_local(ME, "classify 실패 -> CPU 재시도. ");
    [pred, score] = classify(net, dsPred, "ExecutionEnvironment", "cpu", "MiniBatchSize", mbEval);
end

classesStr = string(classesStr);
P = score;
if size(P,2) ~= numel(classesStr)
    P = zeros(numel(Ytrue), numel(classesStr));
end

[conf1, idx1] = max(P, [], 2);
P2 = P;
for i=1:size(P2,1)
    P2(i, idx1(i)) = -inf;
end
[conf2, idx2] = max(P2, [], 2);

top1 = string(classesStr(idx1));
top2 = string(classesStr(idx2));

gradeNum = (1:numel(classesStr))';
expected = P * gradeNum;

epsv = 1e-12;
ent = -sum(P .* log(P+epsv), 2);

gt = categorical(string(Ytrue), classesStr);
pr = categorical(string(pred), classesStr);
cm = confusionmat(gt, pr, "Order", categorical(classesStr, classesStr));

acc = mean(gt==pr);

F1 = zeros(numel(classesStr),1);
Prec = zeros(numel(classesStr),1);
Rec  = zeros(numel(classesStr),1);
Supp = zeros(numel(classesStr),1);
for i=1:numel(classesStr)
    tp = cm(i,i);
    fp = sum(cm(:,i)) - tp;
    fn = sum(cm(i,:)) - tp;
    prec = tp / max(1, tp+fp);
    rec  = tp / max(1, tp+fn);
    f1 = 2*prec*rec / max(eps, prec+rec);
    Prec(i)=prec; Rec(i)=rec; F1(i)=f1;
    Supp(i)=sum(cm(i,:));
end
macroF1 = mean(F1);

metrics = struct("Accuracy",acc,"MacroF1",macroF1);

sumT = table(string(tag), numel(Ytrue), acc, macroF1, mean(ent), median(ent), ...
    'VariableNames',["Tag","N","Accuracy","MacroF1","MeanEntropy","MedianEntropy"]);

cmT = array2table(cm, "VariableNames", "Pred_"+classesStr, "RowNames", "GT_"+classesStr);
cmT.RowName = string(cmT.Properties.RowNames);
cmT.Properties.RowNames = {};

pcT = table(classesStr(:), Supp, Prec, Rec, F1, ...
    'VariableNames',["Class","Support","Precision","Recall","F1"]);

errIdx = find(gt~=pr);
topErrT = table();
if ~isempty(errIdx)
    [~, ord] = sort(conf1(errIdx), "descend");
    errIdx = errIdx(ord);
    errIdx = errIdx(1:min(cfg.maxErrorRows, numel(errIdx)));

    topErrT.ImageFile = string(Tinfo.ImageFile(errIdx));
    topErrT.JsonFile  = string(Tinfo.JsonFile(errIdx));
    topErrT.GT   = string(gt(errIdx));
    topErrT.Pred = string(pr(errIdx));
    topErrT.Top1 = top1(errIdx);
    topErrT.Conf1= conf1(errIdx);
    topErrT.Top2 = top2(errIdx);
    topErrT.Conf2= conf2(errIdx);
    topErrT.ExpectedGrade = expected(errIdx);
    topErrT.Entropy = ent(errIdx);

    if ismember("ISO", Tinfo.Properties.VariableNames), topErrT.ISO = Tinfo.ISO(errIdx); end
    if ismember("lux", Tinfo.Properties.VariableNames), topErrT.lux = Tinfo.lux(errIdx); end
    if ismember("shutter", Tinfo.Properties.VariableNames), topErrT.shutter = Tinfo.shutter(errIdx); end
    if ismember("fstop", Tinfo.Properties.VariableNames), topErrT.fstop = Tinfo.fstop(errIdx); end
    if ismember("humidity", Tinfo.Properties.VariableNames), topErrT.humidity = Tinfo.humidity(errIdx); end
    if ismember("humidity_state", Tinfo.Properties.VariableNames), topErrT.humidity_state = string(Tinfo.humidity_state(errIdx)); end
    if ismember("rock_type2", Tinfo.Properties.VariableNames), topErrT.rock_type2 = string(Tinfo.rock_type2(errIdx)); end
else
    topErrT = table("Size",[0 1], "VariableTypes","string", "VariableNames","NoErrors");
end

if cfg.saveLightCsv
    lightT = table();
    lightT.ImageFile = string(Tinfo.ImageFile);
    lightT.GT   = string(gt);
    lightT.Pred = string(pr);
    lightT.Top1 = top1;
    lightT.Conf1= conf1;
    lightT.Top2 = top2;
    lightT.Conf2= conf2;
    lightT.ExpectedGrade = expected;
    lightT.Entropy = ent;

    csvPath = fullfile(dirReports, "predictions_"+lower(string(tag))+"_light.csv");
    try
        writetable(lightT, csvPath);
        fprintf("[Saved] %s\n", csvPath);
    catch ME
        warnME_local(ME, "Light CSV 저장 실패. ");
    end
end

xlsxPath = fullfile(dirReports, "report_"+lower(string(tag))+"_light.xlsx");
try
    writetable(sumT,    xlsxPath, "Sheet","Summary",   "WriteMode","overwritesheet", "UseExcel",false);
    writetable(cmT,     xlsxPath, "Sheet","Confusion", "WriteMode","overwritesheet", "UseExcel",false);
    writetable(pcT,     xlsxPath, "Sheet","PerClass",  "WriteMode","overwritesheet", "UseExcel",false);
    writetable(topErrT, xlsxPath, "Sheet","TopErrors", "WriteMode","overwritesheet", "UseExcel",false);
    fprintf("[Saved] %s\n", xlsxPath);
catch ME
    warnME_local(ME, "Excel 저장 실패. ");
end

try
    fig = figure("Visible","off");
    confusionchart(cm, cellstr(classesStr));
    title("Confusion Matrix - "+string(tag));
    saveas(fig, fullfile(dirPlots, "confusion_"+lower(string(tag))+".png"));
    close(fig);
catch ME
    warnME_local(ME, "confusionchart 저장 실패(무시). ");
    try close(fig); catch, end
end

fprintf("[Info] %s: Accuracy=%.4f, MacroF1=%.4f\n", string(tag), acc, macroF1);
end

function dsPred = dropResponseIfCombined_local(ds)
dsPred = ds;
try
    if isa(ds, "matlab.io.datastore.CombinedDatastore")
        dsPred = transform(ds, @(data) data{1});
    end
catch
    dsPred = ds;
end
end

%% =====================================================================
%% helpers: bad image/json logging
%% =====================================================================
function logBadImage_local(filename, ME, cfg)
try
    logPath = string(cfg.badImgCsv);
    if ~isfile(logPath)
        fid = fopen(char(logPath), 'w');
        if fid>0
            fprintf(fid, "time,filename,message\n");
            fclose(fid);
        end
    end
    fid = fopen(char(logPath), 'a');
    if fid>0
        msg = string(ME.message);
        msg = replace(msg, ",", ";");
        fprintf(fid, "%s,%s,%s\n", string(datetime("now","Format","yyyy-MM-dd HH:mm:ss")), string(filename), msg);
        fclose(fid);
    end
catch
end
end

function logBadJson_local(jsonPath, ME, cfg)
try
    logPath = string(cfg.badJsonCsv);
    if ~isfile(logPath)
        fid = fopen(char(logPath), 'w');
        if fid>0
            fprintf(fid, "time,json_path,message\n");
            fclose(fid);
        end
    end
    fid = fopen(char(logPath), 'a');
    if fid>0
        msg = string(ME.message);
        msg = replace(msg, ",", ";");
        fprintf(fid, "%s,%s,%s\n", string(datetime("now","Format","yyyy-MM-dd HH:mm:ss")), string(jsonPath), msg);
        fclose(fid);
    end
catch
end
end

%% =====================================================================
%% helpers: JSON field scan summary
%% =====================================================================
function stat = scanJsonFields_local(s, stat, maxRows)
pairs = flattenJson_local(s, "", maxRows);
for i=1:size(pairs,1)
    k = pairs{i,1};
    t = pairs{i,2};
    ex = pairs{i,3};

    if ~isKey(stat.mapCount, k)
        stat.mapCount(k) = 1;
        stat.mapType(k)  = t;
        stat.mapEx(k)    = ex;
    else
        stat.mapCount(k) = stat.mapCount(k) + 1;
    end
end
end

function pairs = flattenJson_local(x, prefix, maxRows)
pairs = cell(0,3);
if maxRows<=0, return; end

try
    if isstruct(x)
        fn = fieldnames(x);
        for i=1:numel(fn)
            k = fn{i};
            v = x.(k);
            if strlength(prefix)>0
                p2 = prefix + "." + string(k);
            else
                p2 = string(k);
            end
            sub = flattenJson_local(v, p2, maxRows - size(pairs,1));
            pairs = [pairs; sub]; %#ok<AGROW>
            if size(pairs,1) >= maxRows, break; end
        end
    elseif iscell(x)
        if ~isempty(x)
            sub = flattenJson_local(x{1}, prefix + "[]", maxRows);
            pairs = [pairs; sub];
        end
    else
        if isnumeric(x) && isscalar(x)
            pairs(end+1,:) = {char(prefix), "num", char(string(x))};
        elseif (isstring(x) || ischar(x)) && isscalar(x)
            s = string(x);
            if strlength(s)>0
                pairs(end+1,:) = {char(prefix), "str", char(extractBefore(s, min(strlength(s)+1, 60)))};
            end
        elseif islogical(x) && isscalar(x)
            pairs(end+1,:) = {char(prefix), "bool", char(string(x))};
        end
    end
catch
end
end

function writeJsonFieldSummary_local(stat, outCsv)
keys = stat.mapCount.keys;
if isempty(keys)
    return;
end
K = string(keys(:));
C = zeros(numel(K),1);
Ty = strings(numel(K),1);
Ex = strings(numel(K),1);
for i=1:numel(K)
    kk = char(K(i));
    C(i) = stat.mapCount(kk);
    Ty(i)= string(stat.mapType(kk));
    Ex(i)= string(stat.mapEx(kk));
end
T = table(K, C, Ty, Ex, 'VariableNames',["KeyPath","Count","Type","Example"]);
T = sortrows(T, "Count", "descend");
writetable(T, outCsv);
end

%% =====================================================================
%% helpers: warning (지침 준수)
%% =====================================================================
function warnME_local(ME, prefix)
if nargin<2; prefix=""; end
id = string(ME.identifier);
if strlength(id)==0
    id = "resnet18_d1d5:Runtime";
end
warning(char(id), "%s", sprintf("%s%s", string(prefix), string(ME.message)));
end
