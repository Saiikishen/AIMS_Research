%% Subject 3: 400 Hz preprocessing with adjacent bipolar references.
% Configured for Rishina's picture-naming interval previously matched from
% CSV timings to native DC1 pulses. Edit these fields for another subject.
% Existing outputs are never overwritten. Python with NumPy/SciPy is
% required for channel QC.
EDF_PATH="C:/Users/saiik/Downloads/RISHINA EDF/RISHINABADERA~_83136f35-8084-4532-9306-f5ea43fa5c59.edf";
OUTPUT_XLSX="";              % Empty creates timestamped output beside EDF.
ANALYSIS_START_SECONDS=545.3977850564122; % Seconds from EDF start.
ANALYSIS_END_SECONDS=714.6208917880538;
SHAFT_NAMES=["H'","PT'","aTO'","pTO'","vPO'","dPO'","vCU'", ...
    "dCU'","PVNH'","C'","D'","J'","vPMG'","dPMG'"];
MANUAL_EXCLUDE_LABELS=strings(0,1); % Exact EDF labels of known bad contacts.

if isempty(ANALYSIS_START_SECONDS)||isempty(ANALYSIS_END_SECONDS)||isempty(SHAFT_NAMES)
    error('seeg:RunnerSetup','Set the experiment interval and depth SHAFT_NAMES before running.');
end
if ~isfile(EDF_PATH)
    error('seeg:RunnerInput','The configured Subject 3 EDF is missing: %s. Restore it or edit EDF_PATH; also update the interval and shaft labels if selecting another subject.',EDF_PATH);
end
options=struct();
options.AnalysisStartSeconds=ANALYSIS_START_SECONDS;
options.AnalysisEndSeconds=ANALYSIS_END_SECONDS;
options.ShaftNames=SHAFT_NAMES;
options.ExcludeLabels=MANUAL_EXCLUDE_LABELS;
options.TriggerChannel="DC1";
options.TriggerPolarity="negative"; % Set positive for positive-going pulses.
options.MinPulseWidthSeconds=.002;
options.MinTriggerIntervalSeconds=.05;

options.PreprocessingProfile="screen_resample";
options.PythonExecutable="python"; % Or full path to the Python interpreter.
options.PeakQ=30;              % Assumed, configurable; absent from paper text.
options.NotchQ=30;             % Assumed, configurable; absent from paper text.
options.BandpassOrder=4;       % Assumed Butterworth prototype order.
options.TargetSampleRate=400;
options.BandpassHz=[.5 195];
options.FrequencyBand=[50 195];

% Match the current analysis: pooled 500 ms pre-trigger spectra provide
% one mean baseline value at each frequency for each bipolar pair.
options.NormalizationBaseline="pretrigger";
options.NormalizationBands=[50 150;150 195];
options.ComputeWholeTaskPSD=true;
options.BaselineIntervalSeconds=[];
options.ExperimentAfterIntervalSeconds=[];
% Example only, after choosing a FIXED baseline for this subject:
% options.NormalizationBaseline="fixed";
% options.BaselineIntervalSeconds=[245 255];

% Additional 70-170 Hz HFB amplitude measure: five 20 Hz FIR/Hilbert
% envelopes, each normalized by its own mean over this run, then averaged
% and scaled back to uV. This is distinct from the PSD ratios above.
% Compare 400 ms baseline with 800 ms post-trigger trial means, using a
% paired two-sided t test and one BH-FDR family across retained pairs.
options.EnableHFB=true;
options.HFBFDRAlpha=.05;

options.WriteWorkbook=true;options.SaveMat=true;
addpath(fileparts(mfilename('fullpath')));
results=seeg_high_gamma_psd(EDF_PATH,OUTPUT_XLSX,options);
disp(results.LineNoiseQC);
disp(results.HFBSummary(:,{'ElectrodePair','ValidTrials','MeanChangeZ', ...
    'PValue','FDR_QValue','Direction','Activation','SignificantDecrease'}));
fprintf('\nResults: %s\n',results.OutputXlsx);
