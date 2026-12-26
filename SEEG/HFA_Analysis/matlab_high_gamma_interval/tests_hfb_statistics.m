function tests=tests_hfb_statistics
tests=functiontests(localfunctions);
end

function testKnownPairedTAndStandardization(testCase)
[x,fs,times,ids]=fixture([1 2 3 4]);
r=seeg_hfb_statistics(x,fs,0,times,ids,0.05);
verifyEqual(testCase,r.Summary.ValidTrials,4);
verifyEqual(testCase,r.Summary.DegreesFreedom,3);
verifyEqual(testCase,r.Summary.tStatistic,3.872983346207417,'AbsTol',1e-12);
% Independently evaluated Student-t(df=3) two-sided reference value.
verifyEqual(testCase,r.Summary.PValue,0.030466291662170977,'AbsTol',1e-13);
verifyEqual(testCase,r.Summary.BaselineMean_uV,2.5,'AbsTol',1e-12);
verifyEqual(testCase,r.Summary.BaselineSD_uV,sqrt(20/15),'AbsTol',1e-12);
verifyEqual(testCase,r.Summary.BeforeMeanZ,0,'AbsTol',1e-12);
verifyEqual(testCase,r.Trials.DifferenceZ,(1:4)'/sqrt(20/15),'AbsTol',1e-12);
verifyEqual(testCase,r.Summary.StatisticsStatus,"ok");
verifyEqual(testCase,r.Trials.TriggerIndex,ids(:));
end

function testAffineAmplitudeInvariance(testCase)
[x,fs,times,ids]=fixture([1 2 3 4]);
a=seeg_hfb_statistics(x,fs,0,times,ids,0.05);
b=seeg_hfb_statistics(7*x+19,fs,0,times,ids,0.05);
verifyEqual(testCase,a.Trials.BeforeMeanZ,b.Trials.BeforeMeanZ,'AbsTol',1e-12);
verifyEqual(testCase,a.Trials.AfterMeanZ,b.Trials.AfterMeanZ,'AbsTol',1e-12);
verifyEqual(testCase,a.Summary.tStatistic,b.Summary.tStatistic,'AbsTol',1e-12);
verifyEqual(testCase,a.Summary.PValue,b.Summary.PValue,'AbsTol',1e-13);
end

function testIncompleteAndNonfiniteTrialsPreserveIDs(testCase)
[x,fs,times,~]=fixture([1 2 3]);
x(31)=NaN; % Post-window of the middle trial only.
allTimes=[NaN;0.1;times(:);numel(x)/fs-0.1];
ids=[101;7;9;13;17;42];
r=seeg_hfb_statistics(x,fs,0,allTimes,ids,0.05);
verifyEqual(testCase,r.Trials.TriggerIndex,ids);
verifyEqual(testCase,r.Trials.Status,["invalid_trigger_time";"incomplete_window"; ...
    "valid";"nonfinite_samples";"valid";"incomplete_window"]);
verifyEqual(testCase,r.Summary.ValidTrials,2);
verifyEqual(testCase,r.Summary.BaselineSamples,8);
verifyEqual(testCase,r.Summary.DegreesFreedom,1);
verifyEqual(testCase,r.Summary.BaselineSD_uV,sqrt(10/7),'AbsTol',1e-12);
verifyTrue(testCase,all(isnan(r.Trials.BeforeMeanZ([1 2 4 6]))));
end

function testOnsetCeilAndRunClock(testCase)
x=(1:80)'; fs=10; start=100;
r=seeg_hfb_statistics(x,fs,start,[101.03;103],[3;5],0.05);
verifyEqual(testCase,r.Trials.AlignedTriggerTime_s,[101.1;103],'AbsTol',1e-12);
verifyEqual(testCase,r.Trials.BeforeMean_uV,[mean(x(8:11));mean(x(27:30))]);
verifyEqual(testCase,r.Trials.AfterMean_uV,[mean(x(12:19));mean(x(31:38))]);
end

function testOverlappingBaselineSamplesCountPerTrial(testCase)
x=(1:50)'; fs=10;
r=seeg_hfb_statistics(x,fs,0,[1;1.2],[1;2],0.05);
pooled=[x(7:10);x(9:12)];
verifyEqual(testCase,r.Summary.BaselineSamples,8);
verifyEqual(testCase,r.Summary.BaselineMean_uV,mean(pooled));
verifyEqual(testCase,r.Summary.BaselineSD_uV,std(pooled,0));
end

function testNoCandidatesAndNoCompleteTrials(testCase)
r=seeg_hfb_statistics(ones(100,1),10,0,[],[],0.05);
verifyEqual(testCase,height(r.Trials),0);
verifyEqual(testCase,r.Summary.ValidTrials,0);
verifyEqual(testCase,r.Summary.StatisticsStatus,"no_complete_trials");
verifyTrue(testCase,isnan(r.Summary.PValue));
r=seeg_hfb_statistics(ones(100,1),10,0,[0;10],[2;4],0.05);
verifyEqual(testCase,r.Trials.Status,repmat("incomplete_window",2,1));
verifyEqual(testCase,r.Summary.ValidTrials,0);
end

function testZeroBaselineVarianceAndInsufficientTrials(testCase)
r=seeg_hfb_statistics(ones(100,1),10,0,[1;3],[2;4],0.05);
verifyEqual(testCase,r.Summary.StatisticsStatus,"zero_baseline_variance");
verifyEqual(testCase,r.Summary.BeforeMean_uV,1);
verifyTrue(testCase,all(isnan(r.Trials.BeforeMeanZ)));
verifyTrue(testCase,isnan(r.Summary.PValue));
[x,fs,times,ids]=fixture(2);
r=seeg_hfb_statistics(x,fs,0,times,ids,0.05);
verifyEqual(testCase,r.Summary.StatisticsStatus,"insufficient_trials");
verifyEqual(testCase,r.Summary.DegreesFreedom,0);
verifyTrue(testCase,isfinite(r.Summary.MeanChangeZ));
verifyTrue(testCase,isnan(r.Summary.PValue));
end

function testDegenerateDifferencesAreExplicit(testCase)
[x,fs,times,ids]=fixture([0 0 0]);
r=seeg_hfb_statistics(x,fs,0,times,ids,0.05);
verifyEqual(testCase,r.Summary.tStatistic,0);
verifyEqual(testCase,r.Summary.PValue,1);
verifyEqual(testCase,r.Summary.StatisticsStatus,"no_change");
[x,fs,times,ids]=fixture([1 1 1]);
r=seeg_hfb_statistics(x,fs,0,times,ids,0.05);
verifyEqual(testCase,r.Summary.StatisticsStatus,"constant_nonzero_difference");
verifyTrue(testCase,isnan(r.Summary.tStatistic));
verifyTrue(testCase,isnan(r.Summary.PValue));
end

function testTwoSidedSignSymmetry(testCase)
[x,fs,times,ids]=fixture([0.1 0.2 0.3 0.4]);
positive=seeg_hfb_statistics(x,fs,0,times,ids,0.05);
[x,fs,times,ids]=fixture(-[0.1 0.2 0.3 0.4]);
negative=seeg_hfb_statistics(x,fs,0,times,ids,0.05);
verifyEqual(testCase,positive.Summary.tStatistic,-negative.Summary.tStatistic,'AbsTol',1e-12);
verifyEqual(testCase,positive.Summary.PValue,negative.Summary.PValue,'AbsTol',1e-13);
end

function testBHHandOracleTiesMissingAndShape(testCase)
[q,sig]=seeg_bh_fdr([0.01 0.04 0.03 0.002 NaN],0.03);
verifyEqual(testCase,q(1:4),[0.02 0.04 0.04 0.008],'AbsTol',1e-14);
verifyTrue(testCase,isnan(q(5)));
verifyEqual(testCase,sig,[true false false true false]);
[q,sig]=seeg_bh_fdr([0.01;NaN;0.01;0.2],0.05);
verifyEqual(testCase,q([1 3 4]),[0.015;0.015;0.2],'AbsTol',1e-14);
verifyEqual(testCase,sig,[true;false;true;false]);
[q,sig]=seeg_bh_fdr([NaN NaN],0.05);
verifyTrue(testCase,all(isnan(q)));
verifyFalse(testCase,any(sig));
[q,sig]=seeg_bh_fdr([],0.05);
verifyEmpty(testCase,q); verifyEmpty(testCase,sig);
end

function testBHMonotonicityAndValidation(testCase)
p=[1;0;0.9;0.01;0.8;0.04;0.03];
q=seeg_bh_fdr(p,0.05);
[~,order]=sort(p);
verifyGreaterThanOrEqual(testCase,diff(q(order)),zeros(numel(p)-1,1));
verifyGreaterThanOrEqual(testCase,q,p);
verifyLessThanOrEqual(testCase,q,ones(size(q)));
verifyError(testCase,@()seeg_bh_fdr([0.1 Inf],0.05),'seeg:BHProbabilities');
verifyError(testCase,@()seeg_bh_fdr([-0.1 0.1],0.05),'seeg:BHProbabilities');
verifyError(testCase,@()seeg_hfb_statistics(ones(100,1),12,0,1,1,0.05),'seeg:HFBWindowRate');
verifyError(testCase,@()seeg_hfb_statistics(ones(100,1),10,0,[1 2],[1 1],0.05),'seeg:HFBTriggerIndices');
end

function [x,fs,times,ids]=fixture(differences)
fs=10; times=(1:2:2*numel(differences)-1)'; ids=(101:100+numel(differences))';
x=2.5*ones((2*numel(differences)+1)*fs,1);
for k=1:numel(differences)
    sample0=times(k)*fs;
    x(sample0-3:sample0)=[1;2;3;4];
    x(sample0+1:sample0+8)=2.5+differences(k);
end
end
