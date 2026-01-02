function [label, score] = predict_weathering(modelPath, imagePath)
%PREDICT_WEATHERING Run inference with a trained weathering ResNet-18 model.
%   [label, score] = PREDICT_WEATHERING(modelPath, imagePath) loads the
%   saved model (.mat) from modelPath and returns the predicted label and
%   confidence score for the image at imagePath.
%
%   Example:
%       [label, score] = predict_weathering("weathering_resnet18.mat", ...
%           "data/weathering_images/W3_ModeratelyWeathered/sample.jpg");
%
%   This function assumes the model was produced by train_weathering_resnet18.m.

arguments
    modelPath (1,1) string
    imagePath (1,1) string
end

if ~isfile(modelPath)
    error("Model file not found: %s", modelPath);
end
if ~isfile(imagePath)
    error("Image file not found: %s", imagePath);
end

data = load(modelPath, "trainedNet", "inputSize", "classNames");
net = data.trainedNet;
inputSize = data.inputSize;

im = imread(imagePath);
if numel(size(im)) == 2
    im = repmat(im, 1, 1, 3); % grayscale to RGB
end

im = imresize(im, inputSize(1:2));
[label, scores] = classify(net, im);

% Return the top score associated with the predicted label
classIdx = find(data.classNames == label, 1);
score = scores(classIdx);

fprintf("Predicted: %s (%.2f)\n", string(label), score);
end
