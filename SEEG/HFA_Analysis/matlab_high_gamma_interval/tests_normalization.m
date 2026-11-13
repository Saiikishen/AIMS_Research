function tests=tests_normalization
tests=functiontests(localfunctions);
end

function testIdentityAndScaling(testCase)
f=[50;52;54]; baseline=[1;10;100];
r=seeg_baseline_normalize(f,baseline,baseline,baseline,[50 54]);
verifyEqual(testCase,r.BeforeRatio,ones(3,1));
verifyEqual(testCase,r.AfterRatio,ones(3,1));
verifyEqual(testCase,r.Summary.PercentChange,0);
r=seeg_baseline_normalize(f,baseline,4*baseline,baseline,[50 54]);
verifyEqual(testCase,r.Summary.AfterMeanRatio,4);
verifyEqual(testCase,r.Summary.PercentChange,300);
r=seeg_baseline_normalize(f,baseline,0.5*baseline,baseline,[50 54]);
verifyEqual(testCase,r.Summary.AfterMeanRatio,0.5);
verifyEqual(testCase,r.Summary.PercentChange,-50);
end

function testNormalizeBeforeAveraging(testCase)
baseline=[1;100];
r=seeg_baseline_normalize([50;52],baseline,[2;100],baseline,[50 52]);
verifyEqual(testCase,r.Summary.AfterMeanRatio,1.5);
verifyEqual(testCase,r.Summary.PercentChange,50);
verifyNotEqual(testCase,r.Summary.AfterMeanRatio,102/101);
end

function testSummaryIsPeakOfMeanSpectrum(testCase)
f=[50;52]; baseline=[1;10];
before=repmat(baseline,1,2);
after=baseline.*[4 1;1 4];
r=seeg_baseline_normalize(f,before,after,baseline,[50 52]);
verifyEqual(testCase,r.PerTrigger.AfterPeakRatio,[4;4]);
verifyEqual(testCase,r.Summary.AfterPeakRatio,2.5);
verifyEqual(testCase,r.Summary.AfterPeakFrequency_Hz,50); % Lowest tie.
verifyEqual(testCase,r.Summary.ValidTriggers,2);
end

function testInvalidBaselineAndZeroPost(testCase)
f=(50:2:56)'; baseline=[1;0;NaN;2];
r=seeg_baseline_normalize(f,ones(4,1),zeros(4,1),baseline,[50 56]);
verifyEqual(testCase,r.Summary.ValidFrequencyBins,2);
verifyEqual(testCase,r.Summary.InvalidBaselineBins,2);
verifyTrue(testCase,all(isnan(r.BeforeRatio(2:3))));
verifyEqual(testCase,r.Summary.AfterMeanRatio,0);
verifyEqual(testCase,r.Summary.PercentChange,-100);
verifyTrue(testCase,isnan(r.Summary.AfterPeakFrequency_Hz));
r=seeg_baseline_normalize(f,ones(4,1),ones(4,1),zeros(4,1),[50 56]);
verifyTrue(testCase,isnan(r.Summary.AfterMeanRatio));
verifyEqual(testCase,r.Summary.ValidFrequencyBins,0);
verifyEqual(testCase,r.Summary.ValidTriggers,0);
end

function testMultipleBandAndTrialTableOrdering(testCase)
f=(50:2:56)'; before=ones(4,3);
r=seeg_baseline_normalize(f,before,2*before,ones(4,1),[50 52;54 56]);
verifyEqual(testCase,height(r.PerTrigger),6);
verifyEqual(testCase,r.PerTrigger.BandLow_Hz,[50;50;50;54;54;54]);
verifyEqual(testCase,r.PerTrigger.BandHigh_Hz,[52;52;52;56;56;56]);
verifyEqual(testCase,r.PerTrigger.TriggerIndex,[1;2;3;1;2;3]);
verifyEqual(testCase,r.PerTrigger.AfterMeanRatio,2*ones(6,1));
verifyEqual(testCase,height(r.Summary),2);
end

function testPairedFiniteBinsAndZeroBefore(testCase)
f=[50;52];
r=seeg_baseline_normalize(f,[0;0],[1;Inf],[1;1],[50 52]);
verifyEqual(testCase,r.Summary.ValidFrequencyBins,1);
verifyEqual(testCase,r.Summary.AfterMeanRatio,1);
verifyTrue(testCase,isnan(r.Summary.PercentChange));
end

function testBandBoundaryAndNyquist(testCase)
fs=512; n=256; samples=(0:n-1)'; x=(-1).^samples;
win=hann(n,'periodic');
[psd,f]=periodogram(x-mean(x),win,n,fs,'onesided','psd');
manual=abs(fft((x-mean(x)).*win)).^2/(fs*sum(win.^2));
manual=manual(1:n/2+1); manual(2:end-1)=2*manual(2:end-1);
verifyEqual(testCase,psd,manual,'AbsTol',1e-12);
verifyEqual(testCase,f(end),256);
r=seeg_baseline_normalize(f,ones(size(f)),ones(size(f)),ones(size(f)),[50 150;150 256]);
verifyEqual(testCase,r.Summary.TotalFrequencyBins,[51;54]);
verifyEqual(testCase,r.Summary.AfterMeanRatio,[1;1]);
verifyError(testCase,@() seeg_baseline_normalize(f,psd,psd,psd,[150 300]),'seeg:NormalizationBand');
end
