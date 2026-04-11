function resnet50_r2025_stability_patch()
% resnet50_r2025_stability_patch
% MATLAB R2025 기준: 학습 초기 발산 방지용 핵심 패치 모음
% 1) Head LR 축소: 5e-4 -> 1e-4
% 2) Gradient clipping 추가 (L2 norm, 1.0)
% 3) Focal loss pt clamp 완화: 1e-7 -> 1e-4

cfg = struct();
cfg.LR_HEAD = 1e-4;
cfg.FOCAL_GAMMA = 2.0;
cfg.CLASS_WEIGHTS = ones(1,5,'single');

% Example options build (R2025)
opts = build_train_opts_r2025('adam', cfg.LR_HEAD, 10, 32, 4, 1e-4, 'gpu', [], 100, tempdir, {}, {}); %#ok<NASGU>

% Example loss call
Y = randn(1,1,5,8,'single');
T = zeros(1,5,1,8,'single');
for b = 1:8
    T(1,randi(5),1,b) = 1;
end
loss = focal_loss_fn_r2025(Y, T, cfg.FOCAL_GAMMA, cfg.CLASS_WEIGHTS, 5); %#ok<NASGU>
end

function opts = build_train_opts_r2025(solver, lr, epochs, mbSize, gradAccum, wd, execEnv, dsVal, valFreq, ckptDir, extraLR, extraES)
% build_train_opts_r2025
% 핵심 변경:
%   - GradientThreshold / GradientThresholdMethod 추가

args = { ...
    'InitialLearnRate', lr, ...
    'MaxEpochs', epochs, ...
    'MiniBatchSize', mbSize, ...
    'L2Regularization', wd, ...
    'Shuffle', 'every-epoch', ...
    'ExecutionEnvironment', execEnv, ...
    'Verbose', true, ...
    'VerboseFrequency', 20, ...
    'Plots', 'none', ...
    'CheckpointPath', ckptDir, ...
    'GradientThreshold', 1.0, ...
    'GradientThresholdMethod', 'l2norm'};

if ~isempty(dsVal)
    args = [args, {'ValidationData', dsVal, 'ValidationFrequency', valFreq}];
end

% R2025 지원 옵션
args = [args, {'GradientAccumulationFactor', gradAccum}];
args = [args, {'Precision', 'mixed'}];

if ~isempty(extraLR), args = [args, extraLR]; end
if ~isempty(extraES), args = [args, extraES]; end

opts = trainingOptions(solver, args{:});
end

function loss = focal_loss_fn_r2025(Y, T, gamma, classWeights, nC)
% focal_loss_fn_r2025
% 핵심 변경:
%   - pt clamp: max(pt, 1e-4)

Y = stripdims(Y);
T = stripdims(T);

B = numel(Y) / nC;
Y = reshape(Y, nC, B);
T = reshape(T, B, nC).';

Y_max = max(Y, [], 1);
E = exp(Y - Y_max);
P = E ./ sum(E, 1);

pt = sum(T .* P, 1);
pt = max(pt, single(1e-4)); % stability patch

cw = reshape(single(classWeights), nC, 1);
alpha = sum(T .* cw, 1);
fw = (1 - pt) .^ gamma;
loss = -mean(alpha .* fw .* log(pt));
end
