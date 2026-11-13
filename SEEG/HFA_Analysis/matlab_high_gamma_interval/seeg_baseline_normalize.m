function result = seeg_baseline_normalize(frequency, beforePSD, afterPSD, baselinePSD, bands)
%SEEG_BASELINE_NORMALIZE Divide each PSD bin by its fixed baseline power.
% Rows are frequencies; columns are observations/triggers. baselinePSD is
% one positive baseline mean per frequency, in the same units and on the
% SAME frequency grid and with the SAME PSD estimator as the observations.
% Ratios are dimensionless: 1 = baseline, 2 = twice baseline power.
% Normalize before averaging frequencies or observations. Invalid baseline
% bins/observations become NaN, are counted, and are never epsilon-floored.
validateattributes(frequency,{'numeric'},{'vector','real','finite','nonnegative'});
frequency = double(frequency(:));
if any(diff(frequency)<=0), error('seeg:FrequencyGrid','Frequencies must be strictly increasing.'); end
validateattributes(beforePSD,{'numeric'},{'2d','real'});
validateattributes(afterPSD,{'numeric'},{'2d','real'});
validateattributes(baselinePSD,{'numeric'},{'vector','real'});
if ~isequal(size(beforePSD),size(afterPSD)) || size(beforePSD,1)~=numel(frequency) || numel(baselinePSD)~=numel(frequency)
    error('seeg:NormalizationShape','PSD matrices and baseline must use the supplied frequency grid.');
end
validateattributes(bands,{'numeric'},{'2d','real','finite','ncols',2,'nonnegative'});
if isempty(bands) || any(bands(:,1)>=bands(:,2)) || any(bands(:,1)<frequency(1)-1e-9) || any(bands(:,2)>frequency(end)+1e-9)
    error('seeg:NormalizationBand','Each band must be increasing and inside the frequency grid.');
end
baselinePSD = double(baselinePSD(:));
validBaseline = isfinite(baselinePSD) & baselinePSD>0;
valid = validBaseline & isfinite(beforePSD) & beforePSD>=0 & isfinite(afterPSD) & afterPSD>=0;
beforeRatio = nan(size(beforePSD)); afterRatio = beforeRatio;
denominator = repmat(baselinePSD,1,size(beforePSD,2));
beforeRatio(valid) = beforePSD(valid)./denominator(valid);
afterRatio(valid) = afterPSD(valid)./denominator(valid);
valid = valid & isfinite(beforeRatio) & isfinite(afterRatio);
beforeRatio(~valid)=NaN; afterRatio(~valid)=NaN;
nTrials=size(beforePSD,2); nBands=size(bands,1);
metricNames={'BeforePeakRatio','BeforePeakFrequency_Hz','AfterPeakRatio', ...
    'AfterPeakFrequency_Hz','BeforeMeanRatio','AfterMeanRatio','PercentChange'};
perTrial=nan(nBands*nTrials,7); summary=nan(nBands,7);
validBins=zeros(nBands*nTrials,1); totalBins=validBins;
validSummaryBins=zeros(nBands,1); summaryTotalBins=validSummaryBins;
validTrials=zeros(nBands,1); invalidBaselineBins=zeros(nBands,1);
for b=1:nBands
    mask=frequency>=bands(b,1)-1e-9 & frequency<=bands(b,2)+1e-9;
    if ~any(mask), error('seeg:NormalizationBand','No frequency bins in a requested band.'); end
    f=frequency(mask); pre=beforeRatio(mask,:); post=afterRatio(mask,:);
    for t=1:nTrials
        row=(b-1)*nTrials+t;
        perTrial(row,:)=ratioMetrics(f,pre(:,t),post(:,t));
        validBins(row)=nnz(isfinite(pre(:,t)) & isfinite(post(:,t)));
        totalBins(row)=nnz(mask);
    end
    preMean=mean(pre,2,'omitnan'); postMean=mean(post,2,'omitnan');
    summary(b,:)=ratioMetrics(f,preMean,postMean);
    validSummaryBins(b)=nnz(isfinite(preMean)&isfinite(postMean));
    summaryTotalBins(b)=nnz(mask);
    validTrials(b)=nnz(any(isfinite(pre)&isfinite(post),1));
    invalidBaselineBins(b)=nnz(~validBaseline(mask));
end
result=struct('Frequency_Hz',frequency,'BaselinePSD',baselinePSD, ...
    'BeforeRatio',beforeRatio,'AfterRatio',afterRatio,'ValidMask',valid, ...
    'BaselineValidMask',validBaseline,'Units',"ratio to fixed baseline");
result.PerTrigger=[table(repelem(bands(:,1),nTrials,1),repelem(bands(:,2),nTrials,1), ...
    repmat((1:nTrials)',nBands,1),'VariableNames',{'BandLow_Hz','BandHigh_Hz','TriggerIndex'}), ...
    array2table(perTrial,'VariableNames',metricNames), ...
    table(validBins,totalBins,'VariableNames',{'ValidFrequencyBins','TotalFrequencyBins'})];
result.Summary=[array2table(bands,'VariableNames',{'BandLow_Hz','BandHigh_Hz'}), ...
    array2table(summary,'VariableNames',metricNames), ...
    table(validSummaryBins,summaryTotalBins,validTrials,invalidBaselineBins, ...
    'VariableNames',{'ValidFrequencyBins','TotalFrequencyBins','ValidTriggers','InvalidBaselineBins'})];
end

function row=ratioMetrics(f,before,after)
valid=isfinite(before)&isfinite(after);
row=nan(1,7);
if ~any(valid), return; end
f=f(valid); before=before(valid); after=after(valid);
[prePeak,i]=max(before); [postPeak,j]=max(after);
preMean=mean(before); postMean=mean(after);
preFrequency=f(i); postFrequency=f(j);
if prePeak==0, preFrequency=NaN; end
if postPeak==0, postFrequency=NaN; end
change=NaN;
if preMean>0, change=100*(postMean-preMean)/preMean; end
row=[prePeak preFrequency postPeak postFrequency preMean postMean change];
end
