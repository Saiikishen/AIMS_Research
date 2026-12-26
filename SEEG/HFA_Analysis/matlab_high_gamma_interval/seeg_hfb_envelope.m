function h = seeg_hfb_envelope(signal_uV, fs, runIndices)
%SEEG_HFB_ENVELOPE Five-band Hilbert high-frequency broadband amplitude.
% h = seeg_hfb_envelope(signal_uV, fs, [first last])
% first/last are inclusive 1-based samples of one contiguous task run in the
% FULL continuous input. Input voltages and returned amplitude use uV.
%
% Five 20 Hz bands: 70-90, 90-110, 110-130, 130-150, 150-170 Hz.
% Each band uses a symmetric Hamming FIR of order 138 (139 coefficients).
% A centered ONE-PASS convolution removes its 69-sample delay. This is the
% explicit zero-phase implementation chosen here; filtfilt is NOT used,
% because it would square the filter magnitude response/change the method.
% Full-recording reflection padding also supplies context for the Hilbert
% transform. Filtering and Hilbert estimation precede task-run trimming.
%
% Each band envelope is divided by its OWN mean within the specified run.
% The five resulting ratios are averaged. Amplitude_uV is that average
% multiplied by the arithmetic mean of the five original band means.
% Thus NormalizedEnvelope has run mean 1; mean(Amplitude_uV)=Scale_uV.
% This restores the input voltage units; it is not a reconstruction of the
% raw broadband waveform or the Hilbert envelope of a single 70-170 filter.

validateattributes(signal_uV,{'numeric'},{'vector','real','finite','nonempty'});
validateattributes(fs,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(runIndices,{'numeric'},{'vector','numel',2,'real','finite','integer','positive'});
x=double(signal_uV(:)); fs=double(fs); n=numel(x);
order=138; delay=order/2; padding=3*order;
bands=[70 90;90 110;110 130;130 150;150 170];
if fs/2<=bands(end,2)
    error('seeg:HFBRate','HFB extraction requires Nyquist strictly above 170 Hz.');
end
if n<=padding
    error('seeg:HFBLength','At least %d continuous samples are required for reflection padding.',padding+1);
end
first=double(runIndices(1)); last=double(runIndices(2));
if first>last || last>n
    error('seeg:HFBRun','Run indices must satisfy 1 <= first <= last <= recording length.');
end
peak=max(abs(x));
if peak==0
    error('seeg:HFBZeroSignal','Cannot normalize envelopes of an all-zero signal.');
end
signalRMS=peak*sqrt(mean((x/peak).^2));
relativeFloor=1e-12;
meanFloor=relativeFloor*signalRMS;
% Reflection omits duplicated end samples. Valid convolution removes only
% the FIR half-width from each padded side; remaining padding is available
% to the Hilbert transform, reducing artificial circular end discontinuity.
padded=[x(padding+1:-1:2);x;x(end-1:-1:end-padding)];
offset=padding-delay;
runLocation=offset+(first:last);
envelopes=zeros(last-first+1,5);
coefficients=zeros(order+1,5);
for band=1:5
    b=fir1(order,bands(band,:)/(fs/2),'bandpass',hamming(order+1),'scale');
    coefficients(:,band)=b(:);
    filtered=conv(padded,b(:),'valid');
    if any(~isfinite(filtered))
        error('seeg:HFBNonfinite','Filtering produced nonfinite values. Check signal scale.');
    end
    analytic=hilbert(filtered);
    envelopes(:,band)=abs(analytic(runLocation));
end
bandMeans=mean(envelopes,1);
if any(~isfinite(envelopes(:))) || any(~isfinite(bandMeans)) || any(bandMeans<=meanFloor)
    error('seeg:HFBEmptyBand', ...
        'A band envelope mean is nonfinite or <= %.3g uV (1e-12 times signal RMS); cannot normalize it.',meanFloor);
end
ratios=envelopes./bandMeans;
normalized=mean(ratios,2);
scale=mean(bandMeans);
amplitude=normalized*scale;
if any(~isfinite(amplitude))
    error('seeg:HFBNonfinite','Amplitude reconstruction produced nonfinite values.');
end
h=struct('SampleRate_Hz',fs,'FirstSample',first,'BandEdges_Hz',bands, ...
    'BandMeanEnvelope_uV',bandMeans,'NormalizedEnvelope',normalized, ...
    'Amplitude_uV',amplitude,'Scale_uV',scale,'FIRCoefficients',coefficients);
h.Method=struct('FIROrder',order,'Window',"symmetric Hamming", ...
    'FIRPasses',1,'DelayCompensationSamples',delay, ...
    'FullRecordingReflectionSamplesPerSide',padding, ...
    'HilbertContextSamplesPerSide',padding-delay, ...
    'ZeroPhaseChoice',"Centered one-pass symmetric FIR; not forward/reverse filtfilt", ...
    'HilbertOrder',"Hilbert on padded continuous filtered data, then trim run", ...
    'RunIndicesInclusive',[first last], ...
    'BandNormalization',"Each band envelope divided by its own arithmetic run mean", ...
    'AcrossBandCombination',"Arithmetic mean of five normalized band envelopes", ...
    'AmplitudeScale',"Arithmetic mean of five original band mean envelopes", ...
    'InputAndAmplitudeUnits',"uV",'NormalizedUnits',"dimensionless ratio", ...
    'SignalRMS_uV',signalRMS,'RelativeMeanFloor',relativeFloor, ...
    'AbsoluteMeanFloor_uV',meanFloor);
end
