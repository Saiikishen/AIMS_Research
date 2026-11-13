%% Subject 2: fixed-baseline, per-frequency power ratios.
% Run from MATLAB R2020b+ with Signal Processing Toolbox.
% Creates NEW timestamped XLSX/MAT files beside the EDF; never overwrites.
% Ratios are dimensionless. Raw PSD and normalized results stay separate.
EDF_PATH = "C:\Users\saiik\Downloads\language\Abdulla LANGUAGE MAPPING\ABDULLAHMUHAMM_2afdce9e-75f0-4b0f-b347-a603ebdaea8b.edf";
OUTPUT_XLSX = "";

options = struct();
options.AnalysisStartSeconds = 258;
options.AnalysisEndSeconds = 420;
options.TriggerChannel = "DC1";
options.TriggerPolarity = "negative";
options.MinPulseWidthSeconds = 0.002;
options.MinTriggerIntervalSeconds = 0.05;
options.ShaftNames = ["TP'","ER'","H'","PT'","OF'","X'", ...
    "PCU'-Z","A'","B'","D'","I'","J'"];

options.FrequencyBand = [50 256]; % Raw PSD retention and raw peak search.
options.NormalizationBands = [50 150; 150 256];
options.BaselineIntervalSeconds = [245 255];
options.ExperimentAfterIntervalSeconds = [1700 1710];
% Every normalized window uses the same B(f): mean of twenty 500 ms
% baseline periodograms at each frequency. Trigger windows are 500 ms;
% the experiment summaries average twenty nonoverlapping 500 ms windows.
options.WriteWorkbook = true;
options.SaveMat = true;

addpath(fileparts(mfilename('fullpath')));
results = seeg_high_gamma_psd(EDF_PATH, OUTPUT_XLSX, options);
disp(results.NormalizedSummary);
fprintf('\nNormalizedSummary and NormalizedPerTrigger are in:\n%s\n',results.OutputXlsx);

% For calculations returned to MATLAB without creating any files:
% options.WriteWorkbook = false;
% options.SaveMat = false;
