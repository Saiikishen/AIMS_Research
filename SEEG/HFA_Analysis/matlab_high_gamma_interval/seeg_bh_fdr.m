function [qValues, significant] = seeg_bh_fdr(pValues, alpha)
%SEEG_BH_FDR Benjamini-Hochberg adjustment across one subject's tested pairs.
% Pass the full subject vector once, not one pair or trial at a time. NaNs
% represent unavailable tests and are excluded from the number of tests.
% Their q values stay NaN and their significance flags are false. Shape and
% original ordering are preserved. No Statistics Toolbox is required.
if nargin<2 || isempty(alpha), alpha=0.05; end
validateattributes(alpha,{'numeric'},{'scalar','real','finite','>',0,'<',1});
if ~isnumeric(pValues) || ~isreal(pValues) || ...
        (~isvector(pValues) && ~isempty(pValues)) || ...
        any(isinf(pValues(:))) || any(pValues(:)<0 | pValues(:)>1)
    error('seeg:BHProbabilities','P values must be a numeric vector containing [0,1] or NaN.');
end
qValues=nan(size(pValues)); significant=false(size(pValues));
locations=find(~isnan(pValues)); m=numel(locations);
if m==0, return; end
[sortedP,order]=sort(double(pValues(locations)));
sortedP=sortedP(:);
adjusted=sortedP.*m./(1:m)';
% Reverse cumulative minima enforce monotonicity and equal q values for ties.
adjusted=min(1,flipud(cummin(flipud(adjusted))));
qValues(locations(order))=adjusted;
significant(~isnan(qValues))=qValues(~isnan(qValues))<=alpha;
end
