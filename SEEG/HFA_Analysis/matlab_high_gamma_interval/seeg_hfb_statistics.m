function stats = seeg_hfb_statistics(amplitude_uV, fs, runStart_s, triggerTimes_s, triggerIndices, alpha)
%SEEG_HFB_STATISTICS Standardized trial HFB amplitude and paired inference.
% Input amplitude is one continuous selected run. Its first sample occurs at
% runStart_s, in the same clock as triggerTimes_s. Each onset is aligned to
% the first sample at/after it; only floating-point grid errors are snapped.
% Complete [-0.4,0) and [0,0.8) second windows are required for each trial.
% A trial with a nonfinite sample in either window is excluded from BOTH
% the baseline and paired analysis. Original trigger IDs/order are retained.
%
% Baseline mean and sample SD (N-1) pool all valid trial pre-window samples.
% Overlapping pre-windows intentionally count a shared sample once per trial.
% Each run is standardized using that one mean/SD before trial averaging.
% The paired t test is two-sided and uses betainc, without Statistics Toolbox.
% Correct PValue across ALL tested pairs in the subject using seeg_bh_fdr;
% alpha is recorded here and does not imply a subject-level correction.

if nargin<6 || isempty(alpha), alpha=0.05; end
validateattributes(amplitude_uV,{'numeric'},{'vector','real','nonempty'});
validateattributes(fs,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(runStart_s,{'numeric'},{'scalar','real','finite'});
validateattributes(alpha,{'numeric'},{'scalar','real','finite','>',0,'<',1});
if ~isnumeric(triggerTimes_s) || ~isreal(triggerTimes_s) || ...
        (~isvector(triggerTimes_s) && ~isempty(triggerTimes_s))
    error('seeg:HFBTriggers','Trigger times must be a real numeric vector.');
end
if ~isnumeric(triggerIndices) || ~isreal(triggerIndices) || ...
        (~isvector(triggerIndices) && ~isempty(triggerIndices)) || ...
        numel(triggerIndices)~=numel(triggerTimes_s) || ...
        any(~isfinite(triggerIndices(:))) || any(triggerIndices(:)<1) || ...
        any(triggerIndices(:)~=fix(triggerIndices(:))) || ...
        numel(unique(triggerIndices(:)))~=numel(triggerIndices)
    error('seeg:HFBTriggerIndices','Provide one unique positive integer ID per trigger.');
end
x=double(amplitude_uV(:)); fs=double(fs); runStart_s=double(runStart_s);
times=double(triggerTimes_s(:)); ids=double(triggerIndices(:));
windowSamples=fs*[0.4 0.8];
if any(abs(windowSamples-round(windowSamples))>1e-9) || any(round(windowSamples)<1)
    error('seeg:HFBWindowRate','Sampling rate must represent 0.4 and 0.8 s as whole samples.');
end
nPre=round(windowSamples(1)); nPost=round(windowSamples(2)); n=numel(times);
aligned=nan(n,1); before=nan(n,1); after=nan(n,1);
beforeZ=nan(n,1); afterZ=nan(n,1); differenceZ=nan(n,1);
status=repmat("invalid_trigger_time",n,1); valid=false(n,1);
baselineWindows=cell(n,1);
for k=1:n
    if ~isfinite(times(k)), continue; end
    samplePosition=(times(k)-runStart_s)*fs;
    if ~isfinite(samplePosition), continue; end
    % This tolerance reflects arithmetic on the recording clock, rather than
    % a user-visible shift or a fraction of a sample in the analysis window.
    gridTolerance=8*eps(max([1 abs(times(k)) abs(runStart_s)]))*fs;
    if abs(samplePosition-round(samplePosition))<=gridTolerance
        samplePosition=round(samplePosition);
    end
    sample0=ceil(samplePosition); % zero-based index of aligned onset
    aligned(k)=runStart_s+sample0/fs;
    if sample0<nPre || sample0+nPost>numel(x)
        status(k)="incomplete_window";
        continue;
    end
    pre=x(sample0-nPre+1:sample0);
    post=x(sample0+1:sample0+nPost);
    if any(~isfinite(pre)) || any(~isfinite(post))
        status(k)="nonfinite_samples";
        continue;
    end
    before(k)=mean(pre); after(k)=mean(post);
    baselineWindows{k}=pre;
    valid(k)=true; status(k)="valid";
end

summary=struct('ValidTrials',sum(valid),'BaselineMean_uV',NaN, ...
    'BaselineSD_uV',NaN,'BeforeMeanZ',NaN,'AfterMeanZ',NaN, ...
    'MeanChangeZ',NaN,'BeforeMean_uV',NaN,'AfterMean_uV',NaN, ...
    'tStatistic',NaN,'DegreesFreedom',NaN,'PValue',NaN, ...
    'StatisticsStatus',"no_complete_trials",'BaselineSamples',sum(valid)*nPre, ...
    'Alpha',double(alpha));
if any(valid)
    baseline=vertcat(baselineWindows{valid});
    summary.BaselineMean_uV=mean(baseline);
    summary.BaselineSD_uV=std(baseline,0);
    summary.BeforeMean_uV=mean(before(valid));
    summary.AfterMean_uV=mean(after(valid));
    if ~isfinite(summary.BaselineMean_uV) || ~isfinite(summary.BaselineSD_uV)
        summary.StatisticsStatus="nonfinite_baseline_statistics";
        status(valid)="nonfinite_baseline_statistics";
    elseif summary.BaselineSD_uV==0
        summary.StatisticsStatus="zero_baseline_variance";
        status(valid)="zero_baseline_variance";
    else
        beforeZ(valid)=(before(valid)-summary.BaselineMean_uV)/summary.BaselineSD_uV;
        afterZ(valid)=(after(valid)-summary.BaselineMean_uV)/summary.BaselineSD_uV;
        differenceZ(valid)=afterZ(valid)-beforeZ(valid);
        summary.BeforeMeanZ=mean(beforeZ(valid));
        summary.AfterMeanZ=mean(afterZ(valid));
        summary.MeanChangeZ=mean(differenceZ(valid));
        summary.DegreesFreedom=sum(valid)-1;
        if sum(valid)<2
            summary.StatisticsStatus="insufficient_trials";
        else
            % A paired t test is invariant to a shared positive baseline SD.
            % Raw trial differences avoid extra cancellation from subtracting
            % separately standardized values. The 32-ULP tolerance handles
            % roundoff only; it is not a biological minimum-effect threshold.
            differences=after(valid)-before(valid);
            roundoff=32*eps(max(abs([before(valid);after(valid)])));
            constantDifference=max(differences)-min(differences)<=roundoff;
            if constantDifference && abs(mean(differences))<=roundoff
                summary.tStatistic=0; summary.PValue=1;
                summary.StatisticsStatus="no_change";
            elseif constantDifference
                summary.StatisticsStatus="constant_nonzero_difference";
            else
                summary.tStatistic=mean(differences)/(std(differences,0)/sqrt(sum(valid)));
                df=summary.DegreesFreedom;
                summary.PValue=betainc(df/(df+summary.tStatistic^2),df/2,0.5);
                summary.StatisticsStatus="ok";
            end
        end
    end
end
stats=struct;
stats.Trials=table(ids,times,aligned,before,after,beforeZ,afterZ,differenceZ,status, ...
    'VariableNames',{'TriggerIndex','TriggerTime_s','AlignedTriggerTime_s', ...
    'BeforeMean_uV','AfterMean_uV','BeforeMeanZ','AfterMeanZ','DifferenceZ','Status'});
stats.Summary=summary;
stats.Method=struct('BeforeWindow_s',[-0.4 0],'AfterWindow_s',[0 0.8], ...
    'WindowEndpoint',"start inclusive, end exclusive", ...
    'Baseline',"Pooled samples of complete finite trial pre-windows; overlapping samples repeated per trial", ...
    'StandardDeviation',"Sample SD with N-1 denominator", ...
    'Test',"Two-sided paired t test on trial means", ...
    'Multiplicity',"Apply BH FDR across all tested electrode pairs in the subject", ...
    'Alignment',"First sample at or after onset, allowing floating-point grid tolerance");
end
