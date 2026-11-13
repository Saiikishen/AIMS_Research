%% Trigger-locked bipolar sEEG PSD (80-150 Hz).
% Run this script. Choose an EDF when prompted, or set EDF_PATH below.
% Requires MATLAB R2020b+ and Signal Processing Toolbox.
% The output workbook and MAT spectra are written beside the input EDF.
EDF_PATH = "C:\Users\saiik\Downloads\language\Hisham edf\HISHAM~ IVM_0c599e24-4c6f-4a45-a8fd-a73f746bda6d.edf";
OUTPUT_XLSX = ""; % Empty creates a new timestamped workbook.

options = struct();
% Analysis interval, in seconds from EDF start. Example: 200 to 400 seconds.
% Keep 0 and Inf to analyze the full recording. Each retained trigger must
% have BOTH 500 ms windows fully inside a specified interval.
options.AnalysisStartSeconds = 204;   % Change to your desired start time.
options.AnalysisEndSeconds = 370;   % Change to your desired end time.

% DC1 is labelled TRIGGER in the inspected acquisition. The function also
% accepts DC1 automatically when TRIGGER is absent (and vice versa).
options.TriggerChannel = "TRIGGER";
options.TriggerPolarity = "positive";
options.TriggerThreshold = [];      % Auto: midway from median to pulse peak.
options.TriggerResetThreshold = []; % Auto hysteresis; native EDF units.
options.MinPulseWidthSeconds = 0.002;
options.MinTriggerIntervalSeconds = 0.05;

% Named depth-electrode shafts in the sample; excludes scalp EEG, unnamed
% inputs and C-numbered placeholders. ALL adjacent pairs on these shafts
% are included. Missing FP5 is NOT replaced or bridged.
options.ShaftNames = ["TP","FP","aX","pX","Y","AF","MF","SMA", ...
    "A","B","P","dPO","Lp","La","Lv","I"];
options.ElectrodeLabels = strings(0,1); % Optional EXACT EDF labels instead.
options.ExcludeLabels = strings(0,1);   % E.g. ["AF3";"I5"] for known bad contacts.
options.SaveMat = true;                % Retain all 80-150 Hz PSD curves.

addpath(fileparts(mfilename('fullpath')));
results = seeg_high_gamma_psd(EDF_PATH, OUTPUT_XLSX, options);
fprintf('\nOpen the PeaksByTrigger sheet in:\n%s\n', results.OutputXlsx);
