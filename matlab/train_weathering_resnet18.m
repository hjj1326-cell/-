% train_weathering_resnet18.m
% Train a ResNet-18 model to classify igneous core weathering grades.
% MATLAB R2025a compatible.
%
% Expected dataset layout (per ISRM-inspired weathering grades):
% data/weathering_images/
%   W1_Fresh/
%   W2_SlightlyWeathered/
%   W3_ModeratelyWeathered/
%   W4_HighlyWeathered/
%   W5_CompleteWeathering/
%
% Each subfolder should contain RGB images of rock cores for that class.
% If you only have a train/validation split already, point `dataRoot` to the
% parent folder and set `useHoldoutSplit = false`.

%% User inputs
% Root folder that contains the class subfolders listed above.
dataRoot = fullfile(pwd, "data", "weathering_images");

% Percentage split applied when `useHoldoutSplit` is true.
trainRatio = 0.7;
validationRatio = 0.15; % remainder is used for testing.
useHoldoutSplit = true;

% Training hyperparameters
miniBatchSize = 32;
maxEpochs = 30;
initialLearnRate = 1e-3;

% Where to save the trained model
modelOut = fullfile(pwd, "weathering_resnet18.mat");

%% Load datastore
if ~isfolder(dataRoot)
    error("Data folder not found: %s. Populate it with class subfolders.", dataRoot);
end

imds = imageDatastore(dataRoot, ...
    IncludeSubfolders = true, ...
    LabelSource = "foldernames");

% Ensure reproducibility for randomized splits
rng(42);

if useHoldoutSplit
    % Split into train/validation/test with per-class balancing
    [imdsTrain, imdsValidation, imdsTest] = splitEachLabel(imds, ...
        trainRatio, validationRatio, "randomized");
else
    % Assume external split with 'train', 'validation', 'test' folders
    imdsTrain = imageDatastore(fullfile(dataRoot, "train"), IncludeSubfolders = true, LabelSource = "foldernames");
    imdsValidation = imageDatastore(fullfile(dataRoot, "validation"), IncludeSubfolders = true, LabelSource = "foldernames");
    imdsTest = imageDatastore(fullfile(dataRoot, "test"), IncludeSubfolders = true, LabelSource = "foldernames");
end

classNames = categories(imdsTrain.Labels);
fprintf("Loaded %d training images across %d classes.\n", numel(imdsTrain.Files), numel(classNames));

%% Augmentation and resizing
inputSize = [224 224 3];
augmenterTrain = imageDataAugmenter( ...
    RandRotation = [-5 5], ...
    RandXReflection = true, ...
    RandXScale = [0.9 1.1], ...
    RandYScale = [0.9 1.1], ...
    RandXTranslation = [-10 10], ...
    RandYTranslation = [-10 10]);

augmenterVal = imageDataAugmenter();

augimdsTrain = augmentedImageDatastore(inputSize(1:2), imdsTrain, DataAugmentation = augmenterTrain);
augimdsValidation = augmentedImageDatastore(inputSize(1:2), imdsValidation, DataAugmentation = augmenterVal);
augimdsTest = augmentedImageDatastore(inputSize(1:2), imdsTest, DataAugmentation = augmenterVal);

%% Prepare network
baseNet = resnet18; % Requires Deep Learning Toolbox Model for ResNet-18 support package
lgraph = layerGraph(baseNet);

% Replace final layers for transfer learning
numClasses = numel(classNames);
newFC = fullyConnectedLayer(numClasses, ...
    Name = "fc_weathering", ...
    WeightLearnRateFactor = 10, ...
    BiasLearnRateFactor = 10);
newClassLayer = classificationLayer(Name = "classoutput_weathering");

lgraph = replaceLayer(lgraph, "fc1000", newFC);
lgraph = replaceLayer(lgraph, "ClassificationLayer_predictions", newClassLayer);

%% Training options
validationFrequency = max(1, floor(numel(imdsTrain.Files) / miniBatchSize));
options = trainingOptions("sgdm", ...
    MiniBatchSize = miniBatchSize, ...
    MaxEpochs = maxEpochs, ...
    InitialLearnRate = initialLearnRate, ...
    LearnRateSchedule = "piecewise", ...
    LearnRateDropFactor = 0.1, ...
    LearnRateDropPeriod = 10, ...
    Momentum = 0.9, ...
    L2Regularization = 1e-4, ...
    Shuffle = "every-epoch", ...
    ValidationData = augimdsValidation, ...
    ValidationFrequency = validationFrequency, ...
    ExecutionEnvironment = "auto", ...
    Plots = "training-progress", ...
    Verbose = true);

%% Train
[trainedNet, trainInfo] = trainNetwork(augimdsTrain, lgraph, options);

%% Evaluate
[YPred, scores] = classify(trainedNet, augimdsTest);
testLabels = imdsTest.Labels;

accuracy = mean(YPred == testLabels);
fprintf("Test accuracy: %.2f%%\n", accuracy * 100);

% Visual diagnostics
figure;
confusionchart(testLabels, YPred, Title = "Weathering confusion matrix");

% Show a few predictions
idx = randperm(numel(testLabels), min(9, numel(testLabels)));
figure;
for i = 1:numel(idx)
    subplot(3,3,i);
    im = readimage(imdsTest, idx(i));
    imshow(im);
    title(sprintf("GT: %s\nPred: %s (%.2f)", string(testLabels(idx(i))), string(YPred(idx(i))), max(scores(idx(i), :))))
end

display(trainInfo.FinalValidationLoss, "Final validation loss:");

%% Save
save(modelOut, "trainedNet", "classNames", "trainInfo", ...
    "inputSize", "options", "trainRatio", "validationRatio", "useHoldoutSplit", "dataRoot");
fprintf("Model saved to %s\n", modelOut);
