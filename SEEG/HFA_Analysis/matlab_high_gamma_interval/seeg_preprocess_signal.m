function [signal,fs,details] = seeg_preprocess_signal(signal,nativeFs,opts)
%SEEG_PREPROCESS_SIGNAL Continuous signed bipolar preprocessing.
% Legacy is the unchanged 49-51 Hz zero-phase bandstop. screen_resample
% uses anti-alias MATLAB resample, zero-phase Butterworth bandpass and
% zero-phase second-order notches at each 50 Hz harmonic below Nyquist.
% Contact rejection is a separate, native-rate monopolar QC branch.
validateattributes(signal,{'numeric'},{'vector','real','finite','nonempty'});
validateattributes(nativeFs,{'numeric'},{'scalar','real','finite','positive'});
signal=double(signal(:)); fs=double(nativeFs);
profile="legacy";
if isfield(opts,'PreprocessingProfile'), profile=string(opts.PreprocessingProfile); end
if profile=="legacy"
    if fs/2<=51, error('seeg:SampleRate','Legacy notch requires Nyquist above 51 Hz.'); end
    [z,p,k]=butter(2,[49 51]/(fs/2),'stop'); [sos,g]=zp2sos(z,p,k);
    signal=filtfilt(sos,g,signal);
    details=struct('Profile',profile,'NativeSampleRate_Hz',nativeFs, ...
        'OutputSampleRate_Hz',fs,'NotchFrequencies_Hz',50,'EdgeFlagSeconds',2);
    return;
end
if profile~="screen_resample", error('seeg:PreprocessingProfile','Unknown preprocessing profile.'); end
required={'TargetSampleRate','BandpassHz','BandpassOrder','NotchQ'};
for i=1:numel(required)
    if ~isfield(opts,required{i}), error('seeg:PreprocessingOptions','Missing %s.',required{i}); end
end
validateattributes(opts.TargetSampleRate,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(opts.BandpassHz,{'numeric'},{'vector','numel',2,'real','finite','positive'});
validateattributes(opts.BandpassOrder,{'numeric'},{'scalar','integer','positive'});
validateattributes(opts.NotchQ,{'numeric'},{'scalar','real','finite','positive'});
target=double(opts.TargetSampleRate); edges=double(opts.BandpassHz(:)');
if target>nativeFs+1e-9, error('seeg:Upsampling','Preprocessing never upsamples recordings.'); end
if edges(1)>=edges(2) || edges(2)>=target/2
    error('seeg:PreprocessingBand','Bandpass must have 0 < low < high < output Nyquist.');
end
bands=zeros(0,2);
if isfield(opts,'FrequencyBand'), bands=[bands;opts.FrequencyBand(:)']; end
if isfield(opts,'NormalizationBands'), bands=[bands;opts.NormalizationBands]; end
if any(bands(:,1)<edges(1)-1e-9) || any(bands(:,2)>edges(2)+1e-9)
    error('seeg:PreprocessingBand','Analysis bands must lie within the configured bandpass.');
end
[up,down]=rat(target/nativeFs,1e-12);
if abs(nativeFs*up/down-target)>1e-9
    error('seeg:ResamplingRate','Cannot represent output sampling rate accurately.');
end
if up~=down, signal=resample(signal,up,down); end
fs=target;
[z,p,k]=butter(opts.BandpassOrder,edges/(fs/2),'bandpass');
[sos,g]=zp2sos(z,p,k); signal=filtfilt(sos,g,signal);
harmonics=50:50:(fs/2);
% MATLAB's colon endpoint tolerance can include Nyquist even after an eps
% subtraction. Apply an explicit strict mask before designing any notch.
harmonics=harmonics(harmonics<fs/2);
for f0=harmonics
    % Equivalent second-order iirnotch design, without DSP Toolbox.
    omega=2*pi*f0/fs; beta=tan((omega/opts.NotchQ)/2);
    gain=1/(1+beta);
    b=gain*[1 -2*cos(omega) 1];
    a=[1 -2*gain*cos(omega) 2*gain-1];
    signal=filtfilt(b(:),a(:),signal);
end
if any(~isfinite(signal)), error('seeg:NonfiniteData','Preprocessing produced nonfinite data.'); end
details=struct('Profile',profile,'NativeSampleRate_Hz',nativeFs, ...
    'OutputSampleRate_Hz',fs,'ResampleNumerator',up,'ResampleDenominator',down, ...
    'BandpassHz',edges,'BandpassPrototypeOrder',opts.BandpassOrder, ...
    'NotchFrequencies_Hz',harmonics,'NotchQ',opts.NotchQ,'EdgeFlagSeconds',10, ...
    'ResamplingMethod',"MATLAB resample anti-alias FIR; original time origin retained", ...
    'EdgeFlagMeaning',"Conservative 10-second flag; not a guarantee that transients have ended");
end
