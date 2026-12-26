function tests=tests_preprocessing
tests=functiontests(localfunctions);
end

function opts=profile()
opts=struct('PreprocessingProfile',"screen_resample",'TargetSampleRate',400, ...
    'BandpassHz',[.5 195],'BandpassOrder',4,'NotchQ',30, ...
    'FrequencyBand',[50 195],'NormalizationBands',[50 150;150 195]);
end

function testLegacyRegression(testCase)
fs=512;t=(0:fs*12-1)'/fs;x=sin(2*pi*80*t)+.3*cos(2*pi*50*t);
[z,p,k]=butter(2,[49 51]/(fs/2),'stop');[sos,g]=zp2sos(z,p,k);
expected=filtfilt(sos,g,x);
[actual,outFs,details]=seeg_preprocess_signal(x,fs,struct('PreprocessingProfile',"legacy"));
verifyEqual(testCase,actual,expected,'AbsTol',1e-12);
verifyEqual(testCase,outFs,fs);verifyEqual(testCase,details.EdgeFlagSeconds,2);
end

function test400HzLengthAndGrid(testCase)
for fs=[512 2048]
 t=(0:fs*20-1)'/fs;
 [x,outFs,details]=seeg_preprocess_signal(sin(2*pi*80*t),fs,profile());
 verifyEqual(testCase,outFs,400);verifyEqual(testCase,numel(x),8000);
 verifyEqual(testCase,details.NotchFrequencies_Hz,[50 100 150]);
 verifyEqual(testCase,details.EdgeFlagSeconds,10);
 f=(0:100)'*2;
 verifyEqual(testCase,nnz(f>=150&f<=195),23);
 verifyEqual(testCase,max(f(f<=195)),194);
end
end

function testRejectIncompatibleBands(testCase)
opts=profile();opts.FrequencyBand=[150 256];
verifyError(testCase,@()seeg_preprocess_signal(ones(2048,1),2048,opts),'seeg:PreprocessingBand');
opts=profile();opts.TargetSampleRate=512;
verifyError(testCase,@()seeg_preprocess_signal(ones(4000,1),400,opts),'seeg:Upsampling');
opts=profile();opts.BandpassHz=[.5 200];
verifyError(testCase,@()seeg_preprocess_signal(ones(2048,1),2048,opts),'seeg:PreprocessingBand');
end

function testHarmonicsAndSignedSignal(testCase)
fs=2048;t=(0:fs*30-1)'/fs;
x=sum(sin(2*pi*t*[50 80 100 150 180]),2);
[y,outFs]=seeg_preprocess_signal(x,fs,profile());
use=(5*outFs+1):(25*outFs);tt=(use'-1)/outFs;yy=y(use);
for f=[50 100 150]
 amplitude=2*abs(mean(yy.*exp(-2i*pi*f*tt)));
 verifyLessThan(testCase,amplitude,.02);
end
for f=[80 180]
 amplitude=2*abs(mean(yy.*exp(-2i*pi*f*tt)));
 verifyGreaterThan(testCase,amplitude,.8);
end
verifyTrue(testCase,any(yy<0)&&any(yy>0));
end

function testAntiAlias(testCase)
fs=2048;t=(0:fs*30-1)'/fs;
% A 640 Hz source would alias to 160 Hz without anti-alias resampling.
[y,outFs]=seeg_preprocess_signal(sin(2*pi*640*t),fs,profile());
use=(5*outFs+1):(25*outFs);tt=(use'-1)/outFs;
aliasAmplitude=2*abs(mean(y(use).*exp(-2i*pi*160*tt)));
verifyLessThan(testCase,aliasAmplitude,.01);
end

function testAnalysisOptionsFailBeforeReadingEDF(testCase)
opts=struct('PreprocessingProfile',"screen_resample",'FrequencyBand',[150 256]);
verifyError(testCase,@()seeg_high_gamma_psd('does-not-exist.edf','',opts),'seeg:PreprocessingBand');
end

function testPooledBaselineOptions(testCase)
opts=struct('NormalizationBaseline',"pretrigger",'NormalizationBands',[50 150], ...
    'BaselineIntervalSeconds',[0 10]);
verifyError(testCase,@()seeg_high_gamma_psd('does-not-exist.edf','',opts),'seeg:BaselineInterval');
opts.BaselineIntervalSeconds=[];opts.ExperimentAfterIntervalSeconds=[20 30];
verifyError(testCase,@()seeg_high_gamma_psd('does-not-exist.edf','',opts),'seeg:BaselineInterval');
opts.ExperimentAfterIntervalSeconds=[];
verifyError(testCase,@()seeg_high_gamma_psd('does-not-exist.edf','',opts),'seeg:InputFile');
end
