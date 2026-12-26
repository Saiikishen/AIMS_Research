function tests=tests_hfb_envelope
tests=functiontests(localfunctions);
end

function testCarrierGainAndCoefficientConvention(testCase)
fs=400; t=(0:fs*12-1)'/fs;
centers=[80 100 120 140 160]; amplitudes=[1 2 3 4 5];
x=sin(2*pi*t*centers)*amplitudes';
run=[fs*2+1 fs*10];h=seeg_hfb_envelope(x,fs,run);
verifySize(testCase,h.FIRCoefficients,[139 5]);
for k=1:5
    b=fir1(138,h.BandEdges_Hz(k,:)/(fs/2),'bandpass',hamming(139),'scale');
    verifyEqual(testCase,h.FIRCoefficients(:,k),b(:),'AbsTol',1e-14);
    verifyEqual(testCase,b,fliplr(b),'AbsTol',1e-14);
    % Independently evaluate the centered FIR gain at its center carrier.
    gain=sum(b(:).*exp(-1i*2*pi*centers(k)/fs*((0:138)'-69)));
    verifyEqual(testCase,real(gain),1,'AbsTol',1e-12);
    verifyEqual(testCase,imag(gain),0,'AbsTol',1e-12);
end
% The finite FIR has small adjacent-band leakage; allow 2% of the carrier
% amplitude here rather than asserting an ideal brick-wall filter.
verifyEqual(testCase,h.BandMeanEnvelope_uV,amplitudes,'RelTol',.02);
verifyEqual(testCase,mean(h.NormalizedEnvelope),1,'AbsTol',1e-12);
verifyEqual(testCase,mean(h.Amplitude_uV),h.Scale_uV,'AbsTol',1e-12);
verifyEqual(testCase,h.FirstSample,run(1));
verifyEqual(testCase,h.Method.FIRPasses,1);
end

function testAmplitudeModulationRecoveryAndNoDelay(testCase)
fs=400;t=(0:fs*20-1)'/fs;
modulator=1+.35*sin(2*pi*1*t);
carrier=sum(sin(2*pi*t*[80 100 120 140 160]),2);
h=seeg_hfb_envelope(modulator.*carrier,fs,[fs*3+1 fs*17]);
target=modulator(fs*3+1:fs*17);target=target/mean(target);
verifyLessThan(testCase,sqrt(mean((h.NormalizedEnvelope-target).^2)),.02);
% A known 69-sample causal delay would be obvious in a 1 Hz modulator.
[c,lags]=xcorr(h.NormalizedEnvelope-1,target-1,100,'coeff');
[~,i]=max(c);verifyLessThanOrEqual(testCase,abs(lags(i)),1);
end

function testInputScalingAndSign(testCase)
fs=400;t=(0:fs*8-1)'/fs;
x=(1+.2*cos(2*pi*.5*t)).*sum(sin(2*pi*t*[80 100 120 140 160]),2);
run=[fs+1 fs*7];a=seeg_hfb_envelope(x,fs,run);
b=seeg_hfb_envelope(-3*x,fs,run);
verifyEqual(testCase,b.NormalizedEnvelope,a.NormalizedEnvelope,'AbsTol',1e-11);
verifyEqual(testCase,b.Amplitude_uV,3*a.Amplitude_uV,'RelTol',1e-10);
verifyEqual(testCase,b.BandMeanEnvelope_uV,3*a.BandMeanEnvelope_uV,'RelTol',1e-10);
end

function testRunMeansUseOnlyRequestedRun(testCase)
fs=400;t=(0:fs*14-1)'/fs;
envelope=1+.4*cos(2*pi*.13*t);
x=envelope.*sum(sin(2*pi*t*[80 100 120 140 160]),2);
early=seeg_hfb_envelope(x,fs,[fs+1 fs*3]);
late=seeg_hfb_envelope(x,fs,[fs*7+1 fs*9]);
verifyEqual(testCase,mean(early.NormalizedEnvelope),1,'AbsTol',1e-12);
verifyEqual(testCase,mean(late.NormalizedEnvelope),1,'AbsTol',1e-12);
verifyGreaterThan(testCase,abs(early.Scale_uV-late.Scale_uV),.01);
end

function testInvalidInputs(testCase)
verifyError(testCase,@() seeg_hfb_envelope(zeros(1000,1),400,[1 1000]),'seeg:HFBZeroSignal');
verifyError(testCase,@() seeg_hfb_envelope(ones(200,1),400,[1 200]),'seeg:HFBLength');
verifyError(testCase,@() seeg_hfb_envelope(ones(1000,1),340,[1 1000]),'seeg:HFBRate');
verifyError(testCase,@() seeg_hfb_envelope(ones(1000,1),400,[900 1100]),'seeg:HFBRun');
verifyError(testCase,@() seeg_hfb_envelope(ones(1000,1),400,[800 100]),'seeg:HFBRun');
verifyTrue(testCase,didError(@() seeg_hfb_envelope([NaN;ones(1000,1)],400,[1 100])));
verifyTrue(testCase,didError(@() seeg_hfb_envelope(ones(1000,1),400,[1.5 100])));
verifyTrue(testCase,didError(@() seeg_hfb_envelope(ones(1000,2),400,[1 100])));
end

function yes=didError(call)
yes=false;
try
    call();
catch
    yes=true;
end
end
