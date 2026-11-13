function result = seeg_high_gamma_psd(edfPath, outputXlsx, opts)
%SEEG_HIGH_GAMMA_PSD Bipolar PSD in 500 ms pre/post-trigger epochs.
% result = seeg_high_gamma_psd(edfPath, outputXlsx, opts)
% Empty paths open an EDF chooser / generate a timestamped output filename.
% See run_high_gamma_analysis.m for editable settings and HIGH_GAMMA.md.
%
% Peak "amplitude" is PSD in uV^2/Hz, NOT voltage amplitude. Epochs are
% [-0.5,0) and [0,0.5), aligned to the first electrode sample at/after onset.
% A full-epoch periodic Hann periodogram gives 2 Hz frequency-bin spacing.
% A continuous 49-51 Hz zero-phase Butterworth notch precedes epoching.
% Only consecutive contacts on the same shaft form a bipolar derivation.
%
% Options: TriggerChannel, TriggerPolarity, TriggerThreshold (native EDF
% units), TriggerResetThreshold, MinPulseWidthSeconds,
% MinTriggerIntervalSeconds, ShaftNames, ElectrodeLabels (exact EDF labels,
% overrides ShaftNames), ExcludeLabels (exact labels), SaveMat,
% AnalysisStartSeconds (default 0), AnalysisEndSeconds (default Inf).
% FrequencyBand (default [80 150]), WriteWorkbook (default true).
% Optional fixed-baseline ratios: NormalizationBands (N-by-2 Hz limits),
% BaselineIntervalSeconds ([start end]), ExperimentAfterIntervalSeconds.
% See run_subject2_normalized_analysis.m for the 50-150 / 150-256 Hz setup.
% A specified interval retains only triggers whose aligned 500 ms before
% AND after windows fit inside it for every pair. Times remain EDF-relative.
% Default shafts match the supplied acquisition. Change ShaftNames for a
% different implantation. An empty ShaftNames enables generic detection;
% this cannot distinguish a depth contact from a numbered scalp channel.
%
% Requires MATLAB R2020b+ and Signal Processing Toolbox. No Excel install
% or DSP System Toolbox is required. Existing outputs are never replaced.

if nargin < 1, edfPath = ""; end
if nargin < 2, outputXlsx = ""; end
if nargin < 3, opts = struct(); end
opts = settings(opts);
if exist('edfinfo','file') ~= 2 || exist('periodogram','file') ~= 2
    error('seeg:Toolbox', 'MATLAB R2020b+ with Signal Processing Toolbox is required.');
end
if strlength(string(edfPath)) == 0
    [file, folder] = uigetfile({'*.edf','EDF recordings (*.edf)'}, 'Select sEEG EDF');
    if isequal(file,0), error('seeg:Cancelled','No EDF selected.'); end
    edfPath = fullfile(folder,file);
end
edfPath = string(edfPath);
if ~isscalar(edfPath) || ~isfile(edfPath)
    error('seeg:InputFile','EDF file does not exist.');
end
[folder,stem,extension] = fileparts(edfPath);
if ~strcmpi(extension,'.edf'), error('seeg:InputFile','Input must be an .edf file.'); end
if strlength(folder) == 0, folder = string(pwd); end
if strlength(string(outputXlsx)) == 0
    outputXlsx = fullfile(folder,stem + "_high_gamma_" + ...
        string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')) + ".xlsx");
end
outputXlsx = string(outputXlsx);
[outFolder,outStem,outExtension] = fileparts(outputXlsx);
if strlength(outFolder) == 0, outFolder = string(pwd); end
if ~strcmpi(outExtension,'.xlsx') || ~isfolder(outFolder)
    error('seeg:OutputFile','Choose an .xlsx path in an existing directory.');
end
outputXlsx = fullfile(outFolder,outStem + ".xlsx");
matPath = fullfile(outFolder,outStem + ".mat");
if (opts.WriteWorkbook && isfile(outputXlsx)) || (opts.SaveMat && isfile(matPath))
    error('seeg:OutputExists','Output already exists. Choose a new filename.');
end

info = edfinfo(edfPath);
if contains(string(info.Reserved),"EDF+D")
    error('seeg:DiscontinuousEDF','EDF+D has recording gaps. Export continuous segments first.');
end
recordSeconds = seconds(info.DataRecordDuration);
if ~(isfinite(recordSeconds) && recordSeconds > 0)
    error('seeg:EDFHeader','EDF record duration must be positive.');
end
labels = strip(string(info.SignalLabels(:)));
if numel(unique(lower(labels))) ~= numel(labels)
    error('seeg:DuplicateLabel','EDF signal labels must be unique (case-insensitive).');
end
fsAll = double(info.NumSamples(:)) / recordSeconds;
triggerIndex = find(strcmpi(labels,opts.TriggerChannel));
% The supplied exporter renames DC1 to TRIGGER. Do not use the unrelated TRIG.
if isempty(triggerIndex) && any(strcmpi(opts.TriggerChannel,["DC1","TRIGGER"]))
    alias = "TRIGGER";
    if strcmpi(opts.TriggerChannel,"TRIGGER"), alias = "DC1"; end
    triggerIndex = find(strcmpi(labels,alias));
end
if numel(triggerIndex) ~= 1
    error('seeg:TriggerChannel','Cannot find a unique %s (or DC1/TRIGGER alias).',opts.TriggerChannel);
end
[pairs,channels] = makePairs(labels,fsAll,string(info.PhysicalDimensions(:)),triggerIndex,opts);
if isempty(pairs), error('seeg:NoPairs','No adjacent depth-contact pairs. Check ShaftNames/ElectrodeLabels.'); end

reader = struct('Info',info,'RecordSeconds',recordSeconds);
[reader.RawSamples,reader.RawIndex] = rawLayout(edfPath,labels);
reader.NumRecords = double(info.NumDataRecords);
if reader.NumRecords < 0
    fileInfo = dir(edfPath);
    reader.NumRecords = (fileInfo.bytes-double(info.HeaderBytes)) / (2*sum(reader.RawSamples));
end
if reader.NumRecords < 1 || reader.NumRecords ~= fix(reader.NumRecords)
    error('seeg:EDFHeader','Invalid or incomplete EDF data records.');
end
% Continuous EDF+ record timing is verified once. Classic EDF has no gaps
% by definition. Use block-strided reads below to avoid loading a GB-scale
% recording or traversing every channel for every pair.
reader.StartSeconds = 0;
if contains(string(info.Reserved),"EDF+C")
    tt = edfread(edfPath,'SelectedSignals',labels(triggerIndex));
    recordTimes = seconds(tt.Properties.RowTimes);
    if height(tt) ~= reader.NumRecords || any(abs(diff(recordTimes)-recordSeconds) > 1e-7)
        error('seeg:DiscontinuousEDF','EDF record timestamps contain gaps or inconsistent timing.');
    end
    reader.StartSeconds = recordTimes(1);
    clear tt
end
recordingEnd = reader.StartSeconds+reader.NumRecords*recordSeconds;
analysisStart = max(opts.AnalysisStartSeconds,reader.StartSeconds);
analysisEnd = opts.AnalysisEndSeconds;
if isinf(analysisEnd), analysisEnd = recordingEnd; end
if analysisStart >= analysisEnd || analysisEnd > recordingEnd+1e-9
    error('seeg:AnalysisInterval', ...
        'Analysis interval must overlap recorded data and end at or before %.9g seconds.',recordingEnd);
end
dc = readSignal(edfPath,reader,triggerIndex);
[triggers,triggerSettings] = detectTriggers(dc,fsAll(triggerIndex),reader.StartSeconds,opts);
clear dc
allTriggers = triggers;
allNearby = [false; diff(triggers.Onset_s)<0.5] | [diff(triggers.Onset_s)<0.5; false];
selected = true(height(triggers),1);
intervalSpecified = opts.AnalysisStartSeconds ~= 0 || isfinite(opts.AnalysisEndSeconds);
if intervalSpecified
    for pairFs = unique(fsAll(pairs.AnodeIndex))'
        aligned = reader.StartSeconds + ...
            ceil((triggers.Onset_s-reader.StartSeconds)*pairFs-1e-9)/pairFs;
        selected = selected & aligned-0.5 >= analysisStart-1e-9 & ...
            aligned+0.5 <= analysisEnd+1e-9;
    end
end
triggers = triggers(selected,:);
if isempty(triggers)
    error('seeg:NoTriggersInInterval', ...
        'No triggers have complete 500 ms before/after windows inside [%.9g, %.9g) seconds.', ...
        analysisStart,analysisEnd);
end
triggers.OriginalTriggerIndex = triggers.TriggerIndex;
triggers.TriggerIndex = (1:height(triggers))';
otherTrigger = allNearby(selected);
nTriggers = height(triggers);
nPairs = height(pairs);
if 1+2*nTriggers > 16384 || nPairs*nTriggers > 1048575
    error('seeg:ExcelSize','Results exceed Excel dimensions. Analyze a shorter continuous recording.');
end
fprintf('Trigger channel: %s | %d pulses | %d bipolar pairs\n',labels(triggerIndex),nTriggers,nPairs);
fprintf('Analysis interval: [%.9g, %.9g) s | %d of %d detected triggers retained\n', ...
    analysisStart,analysisEnd,nTriggers,height(allTriggers));

metricNames = {'BeforePeakPSD_uV2_Hz','BeforePeakFrequency_Hz', ...
    'AfterPeakPSD_uV2_Hz','AfterPeakFrequency_Hz','BeforeBandPower_uV2', ...
    'AfterBandPower_uV2','BandPowerChange_dB'};
numeric = nan(nPairs*nTriggers,numel(metricNames));
summaryNumeric = nan(nPairs,numel(metricNames));
pairColumn = repelem(pairs.ElectrodePair,nTriggers,1);
triggerColumn = repmat((1:nTriggers)',nPairs,1);
onsetColumn = repmat(triggers.Onset_s,nPairs,1);
alignedColumn = nan(size(onsetColumn));
pairFsColumn = nan(size(onsetColumn));
status = repmat("incomplete_window",numel(onsetColumn),1);
edgeFlag = false(size(onsetColumn));
validCounts = zeros(nPairs,1);
spectra = repmat(struct('ElectrodePair',"",'Frequency_Hz',[], ...
    'BeforePSD_uV2_Hz',[],'AfterPSD_uV2_Hz',[]),nPairs,1);
normalize = ~isempty(opts.NormalizationBands);
normalizedTrials = cell(nPairs,1); normalizedSummary = cell(nPairs,1);
normalizedSpectra = cell(nPairs,1);
cachedIndex = 0; cachedSignal = [];
for p = 1:nPairs
    a = pairs.AnodeIndex(p); b = pairs.CathodeIndex(p);
    fs = fsAll(a);
    requiredUpper = max([opts.FrequencyBand(2);opts.NormalizationBands(:,2)]);
    if fs/2 < requiredUpper-1e-9 || fs/2 <= 51 || abs(fs-fsAll(b)) > 1e-9
        error('seeg:SampleRate','%s requires matching rates with Nyquist >= %g Hz and > 51 Hz.',pairs.ElectrodePair(p),requiredUpper);
    end
    n = round(0.5*fs);
    if abs(n/fs-0.5) > 1e-9
        error('seeg:EpochSamples','%s cannot represent exactly 500 ms at %g Hz.',pairs.ElectrodePair(p),fs);
    end
    if cachedIndex == a
        anode = cachedSignal;
    else
        anode = readSignal(edfPath,reader,a) * microvoltScale(channels.PhysicalUnit(a));
    end
    cathode = readSignal(edfPath,reader,b) * microvoltScale(channels.PhysicalUnit(b));
    bipolar = anode-cathode;
    cachedSignal = cathode; cachedIndex = b;
    clear anode cathode
    if any(~isfinite(bipolar))
        error('seeg:NonfiniteData','Nonfinite samples in %s.',pairs.ElectrodePair(p));
    end
    % Order-2 Butterworth prototype => order-4 bandstop; filtfilt is zero
    % phase with squared magnitude response. SOS avoids numerical issues.
    [z,poles,k] = butter(2,[49 51]/(fs/2),'stop');
    [sos,g] = zp2sos(z,poles,k);
    bipolar = filtfilt(sos,g,bipolar);
    win = hann(n,'periodic');
    frequency = (0:floor(n/2))' * fs/n;
    band = frequency >= opts.FrequencyBand(1)-1e-9 & frequency <= opts.FrequencyBand(2)+1e-9;
    if ~any(band), error('seeg:FrequencyBand','No frequency bins in FrequencyBand.'); end
    f = frequency(band);
    before = nan(numel(f),nTriggers); after = before;
    if normalize
        fullBefore = nan(numel(frequency),nTriggers); fullAfter = fullBefore;
        baselineSignal = intervalSignal(bipolar,opts.BaselineIntervalSeconds,fs,reader.StartSeconds);
        if mod(numel(baselineSignal),n)~=0
            error('seeg:BaselineInterval','Baseline must contain an exact number of complete 500 ms epochs.');
        end
        baselineEpochs = reshape(baselineSignal,n,[]);
        baselineEpochPSD = periodogram(baselineEpochs-mean(baselineEpochs,1),win,n,fs,'onesided','psd');
        baselinePSD = mean(baselineEpochPSD,2);
    end
    for t = 1:nTriggers
        row = (p-1)*nTriggers+t;
        % Ceil avoids assigning a pre-trigger sample to the post epoch.
        sample0 = ceil((triggers.Onset_s(t)-reader.StartSeconds)*fs-1e-9);
        firstPost = sample0+1;
        alignedColumn(row) = reader.StartSeconds+sample0/fs;
        pairFsColumn(row) = fs;
        if firstPost-n < 1 || firstPost+n-1 > numel(bipolar), continue; end
        pre = bipolar(firstPost-n:firstPost-1);
        post = bipolar(firstPost:firstPost+n-1);
        prePsd = periodogram(pre-mean(pre),win,n,fs,'onesided','psd');
        postPsd = periodogram(post-mean(post),win,n,fs,'onesided','psd');
        before(:,t) = prePsd(band); after(:,t) = postPsd(band);
        if normalize, fullBefore(:,t)=prePsd; fullAfter(:,t)=postPsd; end
        numeric(row,:) = metrics(f,before(:,t),after(:,t));
        status(row) = "ok";
        % Informational flag: continuous zero-phase filtering can have
        % boundary transients. No time-domain artifact rejection is claimed.
        edgeFlag(row) = sample0-n < 2*fs || numel(bipolar)-(sample0+n) < 2*fs;
    end
    rows = (p-1)*nTriggers+(1:nTriggers);
    valid = status(rows) == "ok";
    validCounts(p) = nnz(valid);
    if any(valid)
        summaryNumeric(p,:) = metrics(f,mean(before(:,valid),2),mean(after(:,valid),2));
    end
    spectra(p) = struct('ElectrodePair',pairs.ElectrodePair(p),'Frequency_Hz',f, ...
        'BeforePSD_uV2_Hz',before,'AfterPSD_uV2_Hz',after);
    if normalize
        normalized = seeg_baseline_normalize(frequency,fullBefore,fullAfter,baselinePSD,opts.NormalizationBands);
        normalized.PerTrigger.ElectrodePair = repmat(pairs.ElectrodePair(p),height(normalized.PerTrigger),1);
        normalized.PerTrigger = movevars(normalized.PerTrigger,'ElectrodePair','Before',1);
        normalized.PerTrigger.TriggerTime_s = repmat(triggers.Onset_s,size(opts.NormalizationBands,1),1);
        normalized.PerTrigger.AlignedTriggerTime_s = repmat(alignedColumn(rows),size(opts.NormalizationBands,1),1);
        normalized.Summary.ElectrodePair = repmat(pairs.ElectrodePair(p),height(normalized.Summary),1);
        normalized.Summary = movevars(normalized.Summary,'ElectrodePair','Before',1);
        normalized.ElectrodePair = pairs.ElectrodePair(p);
        normalized.BeforePSD_uV2_Hz = fullBefore;
        normalized.AfterPSD_uV2_Hz = fullAfter;
        normalized.BaselineEpochPSD_uV2_Hz = baselineEpochPSD;
        normalized.BaselineIntervalSeconds = opts.BaselineIntervalSeconds;
        if ~isempty(opts.ExperimentAfterIntervalSeconds)
            afterExperiment = intervalSignal(bipolar,opts.ExperimentAfterIntervalSeconds,fs,reader.StartSeconds);
            if numel(afterExperiment)~=numel(baselineSignal)
                error('seeg:ExperimentInterval','Before and after experiment intervals must have equal sample counts.');
            end
            afterExperimentEpochs = reshape(afterExperiment,n,[]);
            expAfterPSD = periodogram(afterExperimentEpochs-mean(afterExperimentEpochs,1),win,n,fs,'onesided','psd');
            % One fixed baseline and one estimator for ALL normalized
            % windows: average the 500 ms spectra independently at each
            % frequency, and divide before band/epoch averaging.
            experiment = seeg_baseline_normalize(frequency,baselineEpochPSD,expAfterPSD,baselinePSD,opts.NormalizationBands);
            normalized.Summary.BeforeExperimentMeanRatio = experiment.Summary.BeforeMeanRatio;
            normalized.Summary.AfterExperimentMeanRatio = experiment.Summary.AfterMeanRatio;
            normalized.Summary.ExperimentPercentChange = experiment.Summary.PercentChange;
            normalized.Summary.ExperimentValidFrequencyBins = experiment.Summary.ValidFrequencyBins;
            normalized.Summary.ExperimentTotalFrequencyBins = experiment.Summary.TotalFrequencyBins;
            normalized.ExperimentFrequency_Hz = frequency;
            normalized.ExperimentBeforePSD_uV2_Hz = baselineEpochPSD;
            normalized.ExperimentAfterPSD_uV2_Hz = expAfterPSD;
            normalized.ExperimentBeforeRatio = experiment.BeforeRatio;
            normalized.ExperimentAfterRatio = experiment.AfterRatio;
            normalized.ExperimentBeforeMeanRatioSpectrum = mean(experiment.BeforeRatio,2,'omitnan');
            normalized.ExperimentAfterMeanRatioSpectrum = mean(experiment.AfterRatio,2,'omitnan');
            normalized.ExperimentAfterIntervalSeconds = opts.ExperimentAfterIntervalSeconds;
        end
        normalizedTrials{p}=normalized.PerTrigger;
        normalizedSummary{p}=normalized.Summary;
        normalizedSpectra{p}=normalized;
    end
    fprintf('  %3d/%d  %-14s  %d valid triggers\n',p,nPairs,pairs.ElectrodePair(p),nnz(valid));
end

result = struct();
result.PerTrigger = [table(pairColumn,triggerColumn,onsetColumn,alignedColumn,pairFsColumn, ...
    'VariableNames',{'ElectrodePair','TriggerIndex','TriggerTime_s','AlignedTriggerTime_s','SampleRate_Hz'}), ...
    array2table(numeric,'VariableNames',metricNames)];
result.PerTrigger.AlignmentOffset_s = alignedColumn-onsetColumn;
result.PerTrigger.BeforeStart_s = alignedColumn-0.5;
result.PerTrigger.BeforeEndExclusive_s = alignedColumn;
result.PerTrigger.AfterStart_s = alignedColumn;
result.PerTrigger.AfterEndExclusive_s = alignedColumn+0.5;
result.PerTrigger.Status = status;
result.PerTrigger.NearRecordingEdge = edgeFlag;
result.PerTrigger.OriginalTriggerIndex = repmat(triggers.OriginalTriggerIndex,nPairs,1);
result.PerTrigger.OtherTriggerWithinWindow = repmat(otherTrigger,nPairs,1);
result.Summary = [table(pairs.ElectrodePair,validCounts,'VariableNames',{'ElectrodePair','ValidTriggers'}), ...
    array2table(summaryNumeric,'VariableNames',metricNames)];
result.Triggers = triggers;
result.AllTriggers = allTriggers;
result.AnalysisInterval = struct('StartSeconds',analysisStart,'EndSeconds',analysisEnd, ...
    'Specified',intervalSpecified,'DetectedTriggers',height(allTriggers), ...
    'ExcludedTriggers',height(allTriggers)-nTriggers);
result.Channels = channels;
result.Pairs = pairs;
result.Spectra = spectra;
if normalize
    result.NormalizedPerTrigger = vertcat(normalizedTrials{:});
    result.NormalizedSummary = vertcat(normalizedSummary{:});
    result.NormalizedSpectra = vertcat(normalizedSpectra{:});
end
result.Options = opts;
result.OutputXlsx = outputXlsx;
result.InputEDF = edfPath;
result.TriggerSettings = triggerSettings;
result.TriggerSettings.Channel = labels(triggerIndex);
result.TriggerSettings.PhysicalUnit = channels.PhysicalUnit(triggerIndex);
result.Settings = metadata(result,reader);
if ~opts.WriteWorkbook
    result.OutputXlsx = "";
    if opts.SaveMat, save(matPath,'result','-v7.3'); fprintf('Saved %s\n',matPath); end
    return;
end

% The requested horizontal layout: two columns for each trigger, with
% BOTH peak PSD and peak frequency in each cell. NumericResults retains
% full-precision numeric values for further analyses.
wide = cell(nPairs+1,1+2*nTriggers);
wide{1,1} = 'Electrode pair';
wide(2:end,1) = cellstr(pairs.ElectrodePair);
for t = 1:nTriggers
    wide{1,2*t} = sprintf('Before trigger %d',t);
    wide{1,2*t+1} = sprintf('After trigger %d',t);
    for p = 1:nPairs
        row = (p-1)*nTriggers+t;
        wide{p+1,2*t} = peakText(numeric(row,1),numeric(row,2),status(row));
        wide{p+1,2*t+1} = peakText(numeric(row,3),numeric(row,4),status(row));
    end
end
summaryDisplay = cell(nPairs+1,3);
summaryDisplay(1,:) = {'Electrode pair','Before trigger (mean PSD)','After trigger (mean PSD)'};
for p = 1:nPairs
    summaryDisplay(p+1,:) = {char(pairs.ElectrodePair(p)), ...
        peakText(summaryNumeric(p,1),summaryNumeric(p,2),"no_valid_triggers"), ...
        peakText(summaryNumeric(p,3),summaryNumeric(p,4),"no_valid_triggers")};
end
staging = string(tempname(outFolder)) + ".xlsx";
cleanup = onCleanup(@() removeStaging(staging));
writecell(wide,staging,'Sheet','PeaksByTrigger','UseExcel',false);
writecell(summaryDisplay,staging,'Sheet','Summary','UseExcel',false);
writetable(result.PerTrigger,staging,'Sheet','NumericResults','UseExcel',false);
writetable(result.Summary,staging,'Sheet','SummaryNumeric','UseExcel',false);
writetable(result.Triggers,staging,'Sheet','Triggers','UseExcel',false);
writetable(result.Channels,staging,'Sheet','Channels','UseExcel',false);
writetable(result.Settings,staging,'Sheet','Settings','UseExcel',false);
if normalize
    writetable(result.NormalizedPerTrigger,staging,'Sheet','NormalizedPerTrigger','UseExcel',false);
    writetable(result.NormalizedSummary,staging,'Sheet','NormalizedSummary','UseExcel',false);
end
if opts.SaveMat, save(matPath,'result','-v7.3'); end
movefile(staging,outputXlsx);
clear cleanup
fprintf('Saved %s\n',outputXlsx);
end

function opts = settings(provided)
opts = struct('TriggerChannel',"DC1",'TriggerPolarity',"positive", ...
    'TriggerThreshold',[],'TriggerResetThreshold',[], ...
    'MinPulseWidthSeconds',0.001,'MinTriggerIntervalSeconds',0.010, ...
    'AnalysisStartSeconds',0,'AnalysisEndSeconds',Inf, ...
    'ShaftNames',["TP","FP","aX","pX","Y","AF","MF","SMA","A","B","P","dPO","Lp","La","Lv","I"], ...
    'ElectrodeLabels',strings(0,1),'ExcludeLabels',strings(0,1),'SaveMat',true, ...
    'WriteWorkbook',true,'FrequencyBand',[80 150], ...
    'NormalizationBands',zeros(0,2),'BaselineIntervalSeconds',[], ...
    'ExperimentAfterIntervalSeconds',[]);
if ~isstruct(provided) || ~isscalar(provided), error('seeg:Options','opts must be a scalar struct.'); end
names = fieldnames(provided);
for i = 1:numel(names)
    if ~isfield(opts,names{i}), error('seeg:Options','Unknown option: %s',names{i}); end
    opts.(names{i}) = provided.(names{i});
end
opts.TriggerChannel = string(opts.TriggerChannel);
opts.TriggerPolarity = lower(string(opts.TriggerPolarity));
if ~isscalar(opts.TriggerChannel) || ~isscalar(opts.TriggerPolarity) || ...
        ~ismember(opts.TriggerPolarity,["positive","negative"])
    error('seeg:Options','Choose one trigger channel and positive/negative polarity.');
end
validateattributes(opts.MinPulseWidthSeconds,{'numeric'},{'scalar','real','finite','nonnegative'});
validateattributes(opts.MinTriggerIntervalSeconds,{'numeric'},{'scalar','real','finite','nonnegative'});
if ~isnumeric(opts.AnalysisStartSeconds) || ~isscalar(opts.AnalysisStartSeconds) || ...
        ~isreal(opts.AnalysisStartSeconds) || ~isfinite(opts.AnalysisStartSeconds) || ...
        opts.AnalysisStartSeconds < 0 || ~isnumeric(opts.AnalysisEndSeconds) || ...
        ~isscalar(opts.AnalysisEndSeconds) || ~isreal(opts.AnalysisEndSeconds) || ...
        isnan(opts.AnalysisEndSeconds) || opts.AnalysisEndSeconds <= opts.AnalysisStartSeconds
    error('seeg:AnalysisInterval','Require 0 <= AnalysisStartSeconds < AnalysisEndSeconds (or Inf).');
end
for name = ["TriggerThreshold","TriggerResetThreshold"]
    if ~isempty(opts.(name)), validateattributes(opts.(name),{'numeric'},{'scalar','real','finite'}); end
end
validateattributes(opts.SaveMat,{'logical'},{'scalar'});
validateattributes(opts.WriteWorkbook,{'logical'},{'scalar'});
validateattributes(opts.FrequencyBand,{'numeric'},{'vector','numel',2,'real','finite','nonnegative'});
opts.FrequencyBand=double(opts.FrequencyBand(:)');
if opts.FrequencyBand(1)>=opts.FrequencyBand(2), error('seeg:FrequencyBand','FrequencyBand must be increasing.'); end
validateattributes(opts.NormalizationBands,{'numeric'},{'2d','ncols',2,'real','finite','nonnegative'});
if any(opts.NormalizationBands(:,1)>=opts.NormalizationBands(:,2))
    error('seeg:NormalizationBand','Normalization bands must have increasing limits.');
end
for name=["BaselineIntervalSeconds","ExperimentAfterIntervalSeconds"]
    value=opts.(name);
    if ~isempty(value)
        validateattributes(value,{'numeric'},{'vector','numel',2,'real','finite','nonnegative'});
        opts.(name)=double(value(:)');
        if value(1)>=value(2), error('seeg:BaselineInterval','Intervals must have increasing limits.'); end
    end
end
if ~isempty(opts.NormalizationBands) && isempty(opts.BaselineIntervalSeconds)
    error('seeg:BaselineInterval','NormalizationBands requires BaselineIntervalSeconds.');
end
if isempty(opts.NormalizationBands) && (~isempty(opts.BaselineIntervalSeconds)||~isempty(opts.ExperimentAfterIntervalSeconds))
    error('seeg:NormalizationBand','Baseline/experiment intervals require NormalizationBands.');
end
opts.ShaftNames = string(opts.ShaftNames(:));
opts.ElectrodeLabels = string(opts.ElectrodeLabels(:));
opts.ExcludeLabels = string(opts.ExcludeLabels(:));
end

function [pairs,channels] = makePairs(labels,fs,units,triggerIndex,opts)
n = numel(labels);
shaft = strings(n,1); contact = nan(n,1); canonical = strings(n,1);
role = repmat("unrecognized_or_auxiliary",n,1);
for name = [opts.ElectrodeLabels; opts.ExcludeLabels]'
    if ~any(strcmpi(labels,name)), error('seeg:UnknownLabel','Configured EDF label not found: %s',name); end
end
for i = 1:n
    clean = regexprep(char(labels(i)),'^(?i)(?:EEG|SEEG)\s+','');
    clean = regexprep(clean,'(?i)[\s_-]*REF$','');
    % In this acquisition P3 is a depth contact, whereas P 3 is scalp EEG.
    % Only explicit selections may relax whitespace in contact labels.
    % Preserve compound shaft names such as PCU'-Z. Digits are still only
    % allowed at the end, so existing bipolar labels cannot become contacts.
    pattern = '^([A-Za-z][A-Za-z'']*(?:-[A-Za-z][A-Za-z'']*)*)[_-]*(\d+)$';
    if ~isempty(opts.ElectrodeLabels)
        pattern = '^([A-Za-z][A-Za-z'']*(?:-[A-Za-z][A-Za-z'']*)*)[ _-]*(\d+)$';
    end
    token = regexp(clean,pattern,'tokens','once');
    if isempty(token), continue; end
    shaft(i) = string(token{1}); contact(i) = str2double(token{2});
    canonical(i) = shaft(i)+string(contact(i));
    auxiliary = any(strcmpi(shaft(i),["DC","ECG","EKG","EOG","EMG","TRIG","TRIGGER","STATUS","EXG","AUX"]));
    if auxiliary, continue; end
    if ~isempty(opts.ElectrodeLabels)
        eligible = any(strcmpi(labels(i),opts.ElectrodeLabels));
    else
        eligible = isempty(opts.ShaftNames) || any(strcmpi(shaft(i),opts.ShaftNames));
    end
    if eligible, role(i) = "unpaired_contact"; else, role(i) = "outside_selected_shafts"; end
    if any(strcmpi(labels(i),opts.ExcludeLabels)), role(i) = "excluded_contact"; end
end
role(triggerIndex) = "trigger";
selected = find(role == "unpaired_contact");
if numel(unique(lower(canonical(selected)))) ~= numel(selected)
    error('seeg:DuplicateContact','Multiple EDF labels map to the same contact. Use exact ElectrodeLabels.');
end
pairName = strings(0,1); anode = zeros(0,1); cathode = zeros(0,1);
groups = unique(lower(shaft(selected)),'stable');
for group = groups'
    indices = selected(strcmpi(shaft(selected),group));
    [~,order] = sort(contact(indices)); indices = indices(order);
    for j = 1:numel(indices)-1
        a = indices(j); b = indices(j+1);
        if contact(b) ~= contact(a)+1, continue; end
        pairName(end+1,1) = canonical(a)+"-"+canonical(b); %#ok<AGROW>
        anode(end+1,1) = a; cathode(end+1,1) = b; %#ok<AGROW>
    end
end
role(unique([anode;cathode])) = "bipolar_contact";
channels = table(labels,canonical,shaft,contact,units,fs,role,'VariableNames', ...
    {'EDFLabel','CanonicalContact','Shaft','ContactNumber','PhysicalUnit','SampleRate_Hz','Role'});
pairs = table(pairName,anode,cathode,'VariableNames',{'ElectrodePair','AnodeIndex','CathodeIndex'});
end

function [samples,index] = rawLayout(path,labels)
% edfinfo omits EDF+ annotation signals. Include their storage in the stride.
fid = fopen(path,'r','ieee-le');
if fid < 0, error('seeg:Read','Cannot open EDF header.'); end
cleanup = onCleanup(@() fclose(fid));
fseek(fid,252,'bof');
n = str2double(char(fread(fid,4,'*char')'));
rawLabels = strip(string(cellstr(char(fread(fid,[16 n],'*char')'))));
fseek(fid,256+216*n,'bof');
samples = str2double(string(cellstr(char(fread(fid,[8 n],'*char')'))));
if any(~isfinite(samples) | samples < 1 | samples ~= fix(samples))
    error('seeg:EDFHeader','Invalid samples-per-record header.');
end
[found,index] = ismember(lower(labels),lower(rawLabels));
if ~all(found), error('seeg:EDFHeader','EDF signal layout does not match metadata.'); end
end

function x = readSignal(path,reader,index)
info = reader.Info;
samples = reader.RawSamples;
rawIndex = reader.RawIndex(index);
perRecord = samples(rawIndex);
offset = double(info.HeaderBytes)+2*sum(samples(1:rawIndex-1));
fid = fopen(path,'r','ieee-le');
if fid < 0, error('seeg:Read','Cannot open EDF.'); end
cleanup = onCleanup(@() fclose(fid));
if fseek(fid,offset,'bof') ~= 0, error('seeg:Read','Cannot seek to EDF signal.'); end
precision = sprintf('%d*int16=>double',perRecord);
[x,count] = fread(fid,[perRecord reader.NumRecords],precision,2*(sum(samples)-perRecord));
if count ~= perRecord*reader.NumRecords, error('seeg:Read','Truncated EDF data.'); end
clear cleanup
dmin = double(info.DigitalMin(index)); dmax = double(info.DigitalMax(index));
pmin = double(info.PhysicalMin(index)); pmax = double(info.PhysicalMax(index));
if dmin == dmax || pmin == pmax, error('seeg:Calibration','Invalid EDF calibration.'); end
% Negative physical gains are intentional in the supplied EDF. Do not
% swap min/max: doing so would reverse the DC trigger polarity.
x = (x(:)-dmin)*((pmax-pmin)/(dmax-dmin))+pmin;
end

function scale = microvoltScale(unit)
unit = lower(strip(string(unit)));
unit = replace(unit,[string(char(181)),string(char(956))],"u");
switch unit
    case "v", scale = 1e6;
    case "mv", scale = 1e3;
    case "uv", scale = 1;
    case "nv", scale = 1e-3;
    otherwise, error('seeg:Units','Unknown EDF voltage unit "%s". Correct the source calibration.',unit);
end
end

function [triggers,details] = detectTriggers(x,fs,startSeconds,opts)
if any(~isfinite(x)), error('seeg:TriggerData','Trigger channel contains nonfinite data.'); end
direction = 1;
if opts.TriggerPolarity == "negative", direction = -1; end
y = direction*x;
baseline = median(y);
high = direction*opts.TriggerThreshold;
if isempty(high), high = baseline+0.5*(max(y)-baseline); end
if max(y)-min(y) <= 1e-12 || high <= baseline && isempty(opts.TriggerResetThreshold)
    error('seeg:NoTriggers','No trigger excursion. Check polarity, channel and thresholds.');
end
low = direction*opts.TriggerResetThreshold;
if isempty(low), low = baseline+0.5*(high-baseline); end
if low >= high, error('seeg:TriggerThreshold','Reset threshold must lie toward baseline from the onset threshold.'); end
up = find(y >= high & [true; y(1:end-1) < high]);
down = find(y <= low & [true; y(1:end-1) > low]);
events = sortrows([up,ones(numel(up),1);down,zeros(numel(down),1)],1);
onsets = zeros(0,1); widths = zeros(0,1); truncated = false(0,1);
armed = false; pulseStart = 0; rejectedWidth = 0; rejectedInterval = 0;
% Ignore a pulse already high at the first sample: its onset is unknown.
for k = 1:size(events,1)+1
    if k <= size(events,1)
        index = events(k,1); isHigh = events(k,2) == 1; atEnd = false;
    else
        index = numel(y)+1; isHigh = false; atEnd = true;
    end
    if isHigh
        if armed, pulseStart = index; armed = false; end
    else
        if pulseStart > 0
            width = (index-pulseStart)/fs;
            onset = startSeconds+(pulseStart-1)/fs;
            if width+1e-12 < opts.MinPulseWidthSeconds
                rejectedWidth = rejectedWidth+1;
            elseif ~isempty(onsets) && onset-onsets(end)+1e-12 < opts.MinTriggerIntervalSeconds
                rejectedInterval = rejectedInterval+1;
            else
                onsets(end+1,1) = onset; widths(end+1,1) = width; %#ok<AGROW>
                truncated(end+1,1) = atEnd; %#ok<AGROW>
            end
        end
        pulseStart = 0; armed = true;
    end
end
if isempty(onsets), error('seeg:NoTriggers','No accepted trigger pulses. Check trigger options.'); end
triggers = table((1:numel(onsets))',onsets,widths,truncated, ...
    'VariableNames',{'TriggerIndex','Onset_s','Duration_s','TruncatedAtEnd'});
details = struct('SampleRate_Hz',fs,'Polarity',opts.TriggerPolarity, ...
    'OnsetThreshold',direction*high,'ResetThreshold',direction*low, ...
    'Baseline',direction*baseline,'Minimum',min(x),'Maximum',max(x), ...
    'RejectedShortPulses',rejectedWidth,'RejectedClosePulses',rejectedInterval);
end

function row = metrics(f,before,after)
[prePeak,i] = max(before); [postPeak,j] = max(after);
preFrequency = f(i); postFrequency = f(j);
if prePeak == 0, preFrequency = NaN; end
if postPeak == 0, postFrequency = NaN; end
% Trapezoidal integration over the configured inclusive PSD ordinates.
prePower = trapz(f,before); postPower = trapz(f,after);
change = NaN;
if prePower > 0 && postPower > 0, change = 10*log10(postPower/prePower); end
row = [prePeak preFrequency postPeak postFrequency prePower postPower change];
end

function value = peakText(psd,frequency,reason)
if ~isfinite(psd)
    value = char("Not calculated: "+reason);
elseif ~isfinite(frequency)
    value = sprintf('%.6g uV^2/Hz; no spectral peak',psd);
else
    value = sprintf('%.6g uV^2/Hz at %g Hz',psd,frequency);
end
end

function tableOut = metadata(result,reader)
d = result.TriggerSettings;
items = {
    'Source EDF',char(result.InputEDF);
    'MATLAB version',version;
    'Trigger channel',char(d.Channel);
    'Trigger physical unit',char(d.PhysicalUnit);
    'Trigger polarity',char(d.Polarity);
    'Onset threshold',sprintf('%.12g',d.OnsetThreshold);
    'Reset threshold',sprintf('%.12g',d.ResetThreshold);
    'Minimum pulse width (s)',sprintf('%g',result.Options.MinPulseWidthSeconds);
    'Minimum onset separation (s)',sprintf('%g',result.Options.MinTriggerIntervalSeconds);
    'Rejected short pulses',sprintf('%d',d.RejectedShortPulses);
    'Rejected close pulses',sprintf('%d',d.RejectedClosePulses);
    'EDF record start (s)',sprintf('%.12g',reader.StartSeconds);
    'Analysis start (s)',sprintf('%.12g',result.AnalysisInterval.StartSeconds);
    'Analysis end exclusive (s)',sprintf('%.12g',result.AnalysisInterval.EndSeconds);
    'Detected triggers in file',sprintf('%d',result.AnalysisInterval.DetectedTriggers);
    'Triggers excluded by interval',sprintf('%d',result.AnalysisInterval.ExcludedTriggers);
    'Interval selection','When an interval is specified, both aligned 500 ms epochs must fit inside it for all pairs.';
    'Trigger numbering','Selected triggers numbered from 1. OriginalTriggerIndex preserves full-recording pulse numbers.';
    'Filter context','Continuous recording is filtered before interval selection; DC detection also uses the full recording.';
    'Bipolar definition','Contact n minus contact n+1 on the same shaft. No gap bridging.';
    'Selected shafts',char(strjoin(result.Options.ShaftNames,', '));
    'Exact electrode selection',char(strjoin(result.Options.ElectrodeLabels,', '));
    'Excluded contacts',char(strjoin(result.Options.ExcludeLabels,', '));
    'Epochs','[-0.5,0) and [0,0.5) seconds; first post sample at/after trigger onset.';
    'PSD method','Mean removal; periodic Hann; one-sided periodogram; NFFT=epoch samples; 2 Hz bins.';
    'Peak search',sprintf('Maximum PSD ordinate in inclusive %g-%g Hz. Lowest frequency wins ties.',result.Options.FrequencyBand);
    'PSD unit','uV^2/Hz (peak PSD, not voltage amplitude).';
    'Filter','Continuous 49-51 Hz Butterworth bandstop, prototype order 2, SOS filtfilt.';
    'Summary','Peak of arithmetic mean PSD curves in linear power across complete epochs.';
    'Band power',sprintf('Trapezoidal PSD integral, %g-%g Hz, uV^2. Change=10*log10(after/before).',result.Options.FrequencyBand);
    'Incomplete epochs','Both before/after results omitted for that pair/trigger; reason retained.';
    'Mains harmonics','Only 50 Hz is notched. 100 and 150 Hz contamination can remain.';
    'Artifact handling','No automatic artifact rejection. Zero-phase filtering can spread artifacts across onset.';
    'Interpretation','Peak/band-power changes are descriptive; no statistical activation test is performed.';
    'Trigger review','Auto thresholds assume a mostly idle DC channel. Inspect pulse count/times and adjust if needed.';
    'EDF calibration','Native physical calibration is respected, including negative gain, then voltage converted to uV.';
    'EDF reference','https://www.mathworks.com/help/signal/ref/edfread.html';
    'PSD reference','https://www.mathworks.com/help/signal/ref/periodogram.html';
    'Filter reference','https://www.mathworks.com/help/signal/ref/filtfilt.html'};
if ~isempty(result.Options.NormalizationBands)
    normalizationItems={
        'Normalization','Per-frequency fixed-baseline power ratio P(f)/B(f), dimensionless. 1 equals baseline power.';
        'Normalization bands (Hz)',mat2str(result.Options.NormalizationBands);
        'Fixed baseline interval (s)',mat2str(result.Options.BaselineIntervalSeconds);
        'Baseline estimator','Arithmetic mean of nonoverlapping 500 ms mean-removed periodic Hann PSDs in the fixed interval, independently per frequency (2 Hz grid).';
        'Normalization order','Divide each frequency bin by B(f) before averaging frequencies or epochs. Summary peak is the peak of the mean normalized spectrum.';
        'Normalized experiment interval (s)',mat2str(result.Options.ExperimentAfterIntervalSeconds);
        'Normalized experiment estimator','Same 500 ms PSD estimator and same B(f) as triggers; average ratios across all nonoverlapping epochs and frequency bins.';
        'Normalized percent change','100*(AfterMeanRatio-BeforeMeanRatio)/BeforeMeanRatio. Zero BeforeMeanRatio gives NaN.';
        'Invalid normalization bins','Baseline <= 0 or nonfinite values give NaN. Means use paired finite bins, with valid/total counts exported. No epsilon floor or clipping.';
        'Normalized Nyquist endpoint','An upper band limit equal to Nyquist is permitted. The one-sided periodogram does not double the Nyquist bin.'};
    items=[items;normalizationItems];
end
tableOut = cell2table(items,'VariableNames',{'Setting','Value'});
end

function signal=intervalSignal(bipolar,interval,fs,startSeconds)
% Sample inclusion is half-open [start,end), relative to EDF start.
first=ceil((interval(1)-startSeconds)*fs-1e-9);
stop=ceil((interval(2)-startSeconds)*fs-1e-9);
if interval(1)<startSeconds-1e-9 || first<0 || stop>numel(bipolar) || stop<=first
    error('seeg:BaselineInterval','Baseline/experiment interval must be fully inside recorded data.');
end
signal=bipolar(first+1:stop);
end

function removeStaging(path)
if isfile(path), delete(path); end
end
