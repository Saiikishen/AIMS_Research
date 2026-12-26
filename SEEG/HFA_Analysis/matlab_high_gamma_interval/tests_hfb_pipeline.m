function tests=tests_hfb_pipeline
% End-to-end synthetic EDF, QC, preprocessing, HFB inference and XLSX checks.
tests=functiontests(localfunctions);
end

function setupOnce(testCase)
[status,message]=system('python -c "import numpy, scipy"');
assumeEqual(testCase,status,0,sprintf('Python NumPy/SciPy needed for EDF QC: %s',message));
folder=tempname;mkdir(folder);testCase.TestData.Folder=folder;
path=fullfile(folder,'synthetic_hfb.edf');output=fullfile(folder,'synthetic_hfb.xlsx');
fs=512;duration=40;t=(0:fs*duration-1)'/fs;
rng(781,'twister');
requested=[5.45 8:3:35];
onsets=ceil(requested*fs)/fs; % Actual representable native DC rising edges.
up=ones(size(t));down=ones(size(t));
for k=1:numel(onsets)
    post=t>=onsets(k) & t<onsets(k)+.8;
    up(post)=1+.8+.7*(k-1)/(numel(onsets)-1);
    down(post)=1-(.45+.20*(k-1)/(numel(onsets)-1));
end
frequencies=[80 110 120 140 160];
carrierUp=sum(sin(2*pi*t*frequencies+[.1 .7 1.3 2.1 2.7]),2)/sqrt(5);
carrierDown=sum(sin(2*pi*t*frequencies+[.9 .3 2.4 1.2 2.9]),2)/sqrt(5);
signal=zeros(numel(t),6);
signal(:,1)=50*up.*carrierUp+6*randn(size(t));
signal(:,3)=60*down.*carrierDown+6*randn(size(t));
signal(:,5)=8*randn(size(t)); % Stationary unmodulated stochastic control.
for onset=onsets
    first=round(onset*fs)+1;
    signal(first:first+ceil(.005*fs)-1,6)=1000;
end
writeClassicEDF(path,{'A1','A2','A3','A4','A5','DC1'},signal,fs);
opts=struct('AnalysisStartSeconds',5,'AnalysisEndSeconds',36, ...
    'TriggerChannel',"DC1",'TriggerPolarity',"positive", ...
    'MinPulseWidthSeconds',.002,'MinTriggerIntervalSeconds',.05, ...
    'ShaftNames',"A",'FrequencyBand',[50 195], ...
    'PreprocessingProfile',"screen_resample",'PythonExecutable',"python", ...
    'TargetSampleRate',400,'BandpassHz',[.5 195], ...
    'BandpassOrder',4,'PeakQ',30,'NotchQ',30, ...
    'NormalizationBands',[50 150;150 195],'NormalizationBaseline',"pretrigger", ...
    'ComputeWholeTaskPSD',true, ...
    'EnableHFB',true,'HFBFDRAlpha',.05,'WriteWorkbook',true,'SaveMat',false);
testCase.TestData.Result=seeg_high_gamma_psd(path,output,opts);
testCase.TestData.Input=path;testCase.TestData.Output=output;
testCase.TestData.Options=opts;testCase.TestData.Onsets=onsets(:);
end

function teardownOnce(testCase)
if isfield(testCase.TestData,'Folder') && isfolder(testCase.TestData.Folder)
    folder=char(testCase.TestData.Folder);
    % Only delete the exact test-created directory under MATLAB's temp root.
    assert(startsWith(lower(folder),lower(char(tempdir))));
    rmdir(folder,'s');
end
end

function testExpectedSignedTaskResponses(testCase)
r=testCase.TestData.Result;s=r.HFBSummary;
verifyEqual(testCase,height(s),4);
verifyEqual(testCase,numel(unique(s.ElectrodePair)),4);
increase=s(s.ElectrodePair=="A1-A2",:);
decrease=s(s.ElectrodePair=="A3-A4",:);
verifyEqual(testCase,height(increase),1);verifyEqual(testCase,height(decrease),1);
verifyGreaterThan(testCase,increase.MeanChangeZ,0);
verifyLessThan(testCase,decrease.MeanChangeZ,0);
verifyLessThan(testCase,increase.PValue,.05);
verifyLessThan(testCase,decrease.PValue,.05);
verifyLessThan(testCase,increase.FDR_QValue,.05);
verifyLessThan(testCase,decrease.FDR_QValue,.05);
verifyTrue(testCase,increase.Activation);
verifyFalse(testCase,decrease.Activation);
verifyTrue(testCase,decrease.SignificantDecrease);
verifyEqual(testCase,increase.TaskResponse,"significant_increase");
verifyEqual(testCase,decrease.TaskResponse,"significant_decrease");
verifyGreaterThanOrEqual(testCase,s.ValidTrials,8*ones(4,1));
verifyTrue(testCase,all(s.FDRIncluded));
verifyTrue(testCase,all(s.FDR_QValue>=s.PValue-1e-14));
verifyFalse(testCase,any(r.LineNoiseQC.Rejected));
% A single stochastic null may be a false positive at the specified alpha;
% no assertion here incorrectly promises zero type-I errors in one draw.
control=s(s.ElectrodePair=="A4-A5",:);
verifyTrue(testCase,isfinite(control.PValue));
end

function testNativeClockAndIndependentEligibility(testCase)
r=testCase.TestData.Result;onsets=testCase.TestData.Onsets;
verifyEqual(testCase,r.HFBTriggers.Onset_s,onsets,'AbsTol',1e-12);
verifyEqual(testCase,height(r.HFBTriggers),11);
verifyEqual(testCase,height(r.Triggers),10);
verifyGreaterThan(testCase,onsets(1)-5,.4);
verifyLessThan(testCase,onsets(1)-5,.5);
verifyFalse(testCase,any(abs(r.Triggers.Onset_s-onsets(1))<1e-12));
trials=r.HFBPerTrigger(r.HFBPerTrigger.ElectrodePair=="A1-A2",:);
verifyEqual(testCase,height(trials),11);
verifyTrue(testCase,all(trials.Status=="valid"));
verifyEqual(testCase,trials.TriggerTime_s,onsets,'AbsTol',1e-12);
verifyGreaterThanOrEqual(testCase,trials.AlignedTriggerTime_s-trials.TriggerTime_s,zeros(11,1));
verifyLessThan(testCase,trials.AlignedTriggerTime_s-trials.TriggerTime_s,(1/400+1e-12)*ones(11,1));
series=r.HFBTimeSeries(r.Pairs.ElectrodePair=="A1-A2");
preMeans=zeros(11,1);postMeans=preMeans;
for k=1:11
    s0=round((trials.AlignedTriggerTime_s(k)-series.TimeOrigin_s)*400);
    preMeans(k)=mean(series.Amplitude_uV(s0-160+1:s0));
    postMeans(k)=mean(series.Amplitude_uV(s0+1:s0+320));
end
verifyEqual(testCase,trials.BeforeMean_uV,preMeans,'AbsTol',1e-11);
verifyEqual(testCase,trials.AfterMean_uV,postMeans,'AbsTol',1e-11);
verifyEqual(testCase,r.PerTrigger.BeforeEndExclusive_s-r.PerTrigger.BeforeStart_s,.5*ones(height(r.PerTrigger),1),'AbsTol',1e-12);
verifyEqual(testCase,r.PerTrigger.AfterEndExclusive_s-r.PerTrigger.AfterStart_s,.5*ones(height(r.PerTrigger),1),'AbsTol',1e-12);
end

function testRunSeriesAndRestoredUnits(testCase)
r=testCase.TestData.Result;
verifyEqual(testCase,numel(r.HFBTimeSeries),4);
for k=1:4
    s=r.HFBTimeSeries(k);
    verifyEqual(testCase,s.SampleRate_Hz,400);
    verifyEqual(testCase,s.TimeOrigin_s,5);
    verifyEqual(testCase,s.EndExclusive_s,36);
    verifyEqual(testCase,numel(s.Amplitude_uV),31*400);
    verifyEqual(testCase,mean(s.NormalizedEnvelope),1,'AbsTol',1e-12);
    verifyEqual(testCase,mean(s.Amplitude_uV),s.Scale_uV,'AbsTol',1e-10);
    verifyEqual(testCase,s.Scale_uV,mean(s.BandMeanEnvelope_uV),'AbsTol',1e-12);
    verifyTrue(testCase,all(s.Amplitude_uV>=0 & isfinite(s.Amplitude_uV)));
end
verifyEqual(testCase,r.PerTrigger.SampleRate_Hz,400*ones(height(r.PerTrigger),1));
end

function testWholeTaskPSDNormalizationAndCoverage(testCase)
r=testCase.TestData.Result;
verifyEqual(testCase,height(r.WholeTaskSummary),8);
increase=r.WholeTaskSummary(r.WholeTaskSummary.ElectrodePair=="A1-A2",:);
verifyGreaterThan(testCase,increase.MeanRatio,ones(2,1));
for k=1:numel(r.WholeTaskSpectra)
    s=r.WholeTaskSpectra(k);
    verifyEqual(testCase,s.WindowStart_s(1),5,'AbsTol',1e-12);
    verifyEqual(testCase,s.WindowEndExclusive_s(end),36,'AbsTol',1e-12);
    verifyEqual(testCase,s.WindowEndExclusive_s-s.WindowStart_s, ...
        .5*ones(s.WindowCount,1),'AbsTol',1e-12);
    verifyLessThanOrEqual(testCase,s.WindowStart_s(2:end),s.WindowEndExclusive_s(1:end-1)+1e-12);
    valid=s.BaselinePSD_uV2_Hz>0 & isfinite(s.BaselinePSD_uV2_Hz);
    verifyEqual(testCase,s.MeanRatio(valid),s.MeanPSD_uV2_Hz(valid)./s.BaselinePSD_uV2_Hz(valid),'AbsTol',1e-12);
    rows=r.WholeTaskSummary(r.WholeTaskSummary.ElectrodePair==s.ElectrodePair,:);
    for b=1:height(rows)
        mask=s.Frequency_Hz>=rows.BandLow_Hz(b) & s.Frequency_Hz<=rows.BandHigh_Hz(b);
        verifyEqual(testCase,rows.MeanRatio(b),mean(s.MeanRatio(mask),'omitnan'),'AbsTol',1e-12);
    end
end
% A partial final 500 ms block must be covered, not silently discarded.
opts=testCase.TestData.Options;opts.WriteWorkbook=false;opts.EnableHFB=false;
opts.AnalysisEndSeconds=35.9875;
partial=seeg_high_gamma_psd(testCase.TestData.Input, ...
    fullfile(testCase.TestData.Folder,'partial.xlsx'),opts);
s=partial.WholeTaskSpectra(1);
verifyEqual(testCase,s.WindowEndExclusive_s(end),35.9875,'AbsTol',1e-12);
verifyLessThanOrEqual(testCase,s.WindowStart_s(2:end),s.WindowEndExclusive_s(1:end-1)+1e-12);
verifyEqual(testCase,s.WindowCount,ceil((s.LastSample-s.FirstSample+1)/s.WindowSamples));
end

function testWorkbookReadbackAndNoOverwrite(testCase)
path=testCase.TestData.Output;
verifyTrue(testCase,isfile(path));
sheets=string(sheetnames(path));
verifyTrue(testCase,all(ismember(["Summary","HFBSummary","HFBTrials","WholeTaskSummary"],sheets)));
saved=readtable(path,'Sheet','HFBSummary','VariableNamingRule','preserve');
expected=testCase.TestData.Result.HFBSummary;
verifyEqual(testCase,height(saved),height(expected));
verifyEqual(testCase,saved.MeanChangeZ,expected.MeanChangeZ,'AbsTol',1e-10);
verifyEqual(testCase,saved.PValue,expected.PValue,'AbsTol',1e-12);
verifyEqual(testCase,saved.FDR_QValue,expected.FDR_QValue,'AbsTol',1e-12);
main=readcell(path,'Sheet','Summary');
verifyTrue(testCase,any(strcmp(string(main(1,:)),"HFBActivation")));
verifyError(testCase,@() seeg_high_gamma_psd(testCase.TestData.Input,path,testCase.TestData.Options),'seeg:OutputExists');
end

function writeClassicEDF(path,labels,values,fs)
% Independent small classic-EDF writer. Physical calibration is 0.1 uV/bit.
ns=numel(labels);records=size(values,1)/fs;
assert(records==fix(records));assert(size(values,2)==ns);
digital=round(values/.1);assert(all(abs(digital(:))<32767));
headerBytes=256+256*ns;
fixed=[field('0',8) field('synthetic test',80) field('HFB regression',80) ...
    field('01.01.26',8) field('00.00.00',8) field(num2str(headerBytes),8) ...
    field('',44) field(num2str(records),8) field('1',8) field(num2str(ns),4)];
columns={labels,repmat({''},1,ns),repmat({'uV'},1,ns), ...
    repmat({'-3276.8'},1,ns),repmat({'3276.7'},1,ns), ...
    repmat({'-32768'},1,ns),repmat({'32767'},1,ns), ...
    repmat({''},1,ns),repmat({num2str(fs)},1,ns),repmat({''},1,ns)};
widths=[16 80 8 8 8 8 8 80 8 32];
header=fixed;
for c=1:numel(columns)
    for channel=1:ns
        header=[header field(columns{c}{channel},widths(c))]; %#ok<AGROW>
    end
end
assert(numel(header)==headerBytes);
fid=fopen(path,'w','ieee-le');assert(fid>=0);cleanup=onCleanup(@() fclose(fid));
fwrite(fid,header,'char');
for record=1:records
    block=digital((record-1)*fs+(1:fs),:);
    fwrite(fid,block,'int16'); % MATLAB columns = EDF channel blocks.
end
clear cleanup
end

function out=field(value,width)
value=char(value);assert(numel(value)<=width);out=[value repmat(' ',1,width-numel(value))];
end
