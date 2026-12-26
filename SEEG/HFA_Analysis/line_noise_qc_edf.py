"""Exact disk-backed line-noise screening for selected native EDF contacts.

CLI: python line_noise_qc_edf.py --request request.json --output report.json
Only a scratch pool is partitioned for the median. The EDF is always read-only.
No rejected channel is deleted from the EDF and DC signals are never modified.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from scipy import signal

if __package__:
    from .preprocessing import pooled_line_noise_threshold
else:
    from preprocessing import pooled_line_noise_threshold


def screen_edf(request):
    path = Path(request['edf_path']).resolve(strict=True)
    names = request['labels']
    if isinstance(names, str):
        names = [names]
    if not names or len({s.casefold() for s in names}) != len(names):
        raise ValueError('Supply unique, explicitly selected neuronal contact labels.')
    auxiliary = r"(?:DC\d+|TRIG(?:GER)?|ECG|EKG|EOG|EMG|OSAT|PR|PLETH|REF|EDF ANNOTATIONS)"
    if any(re.fullmatch(auxiliary, s.strip(), re.I) for s in names):
        raise ValueError('Trigger, reference and auxiliary channels cannot enter the neuronal QC pool.')
    q = float(request['peak_q'])
    mode = request['peak_mode']
    deviation = request['deviation']
    multiplier = float(request.get('threshold_multiplier', 10))
    if not np.isfinite(q) or q <= 0 or mode not in ('causal','zero_phase'):
        raise ValueError('Require positive peak_q and an explicit causal/zero_phase mode.')
    if deviation not in ('mean_about_mean','mean_about_median'):
        raise ValueError('Specify the mean-absolute-deviation center explicitly.')
    with path.open('rb') as stream:
        header = stream.read(256)
        ns = int(header[252:256]); nr = int(header[236:244])
        record_s = float(header[244:252]); header_bytes = int(header[184:192])
        if b'EDF+D' in header[192:236]:
            raise ValueError('Discontinuous EDF must be handled in separate continuous segments.')
        fields = [[stream.read(width).decode('latin1').strip() for _ in range(ns)]
                  for width in [16,80,8,8,8,8,8,80,8,32]]
    labels = fields[0]
    if len(set(labels)) != len(labels):
        raise ValueError('EDF labels must be unique.')
    counts = np.array(fields[8], dtype=int)
    if record_s <= 0 or np.any(counts < 1):
        raise ValueError('Invalid EDF sample counts/record duration.')
    stride = int(counts.sum())
    bytes_data = path.stat().st_size-header_bytes
    if nr == -1:
        nr, remainder = divmod(bytes_data, 2*stride)
        if remainder:
            raise ValueError('Incomplete EDF data record.')
    if nr < 1 or bytes_data != nr*2*stride:
        raise ValueError('EDF data length does not match its header.')
    indices = [labels.index(name) for name in names]
    offsets = np.r_[0,np.cumsum(counts)]
    total = nr*sum(int(counts[i]) for i in indices)
    raw = np.memmap(path,dtype='<i2',mode='r',offset=header_bytes,shape=(nr,stride))
    descriptor, scratch_name = tempfile.mkstemp(prefix='seeg_line_noise_',suffix='.bin',dir=request.get('work_dir'))
    os.close(descriptor)
    scratch = Path(scratch_name)
    pool = None
    try:
        pool = np.memmap(scratch,dtype='float64',mode='w+',shape=(total,))
        cursor = 0; channels = []
        for name,i in zip(names,indices):
            fs = float(counts[i]/record_s)
            if fs <= 100:
                raise ValueError('50 Hz must be strictly below the contact Nyquist frequency.')
            dmin,dmax = float(fields[5][i]),float(fields[6][i])
            pmin,pmax = float(fields[3][i]),float(fields[4][i])
            if dmin == dmax or pmin == pmax:
                raise ValueError(f'Invalid calibration: {name}')
            unit = fields[2][i].lower().replace('\u00b5','u').replace('\u03bc','u')
            scale = {'uv':1.,'mv':1e3,'v':1e6,'nv':1e-3}.get(unit)
            if scale is None:
                raise ValueError(f'Unknown voltage unit for {name}: {fields[2][i]}')
            x = raw[:,offsets[i]:offsets[i+1]].astype(float).reshape(-1)
            x = ((x-dmin)*((pmax-pmin)/(dmax-dmin))+pmin)*scale
            b,a = signal.iirpeak(50.,q,fs=fs)
            filtered = signal.lfilter(b,a,x) if mode=='causal' else signal.filtfilt(b,a,x)
            absolute = np.abs(filtered)
            if not np.isfinite(absolute).all():
                raise ValueError(f'Nonfinite peak-filter output: {name}')
            metric = float(absolute.mean())
            pool[cursor:cursor+absolute.size] = absolute
            cursor += absolute.size
            channels.append({'label':name,'metric_uV':metric,'sample_rate_hz':fs,'samples':absolute.size})
        pool.flush()
        stats = pooled_line_noise_threshold(pool,deviation_definition=deviation,
                    cutoff_multiplier=multiplier,overwrite_input=True)
        for c in channels:
            c['rejected'] = bool(c['metric_uV'] > stats['threshold'])
        return {'channels':channels,'threshold_uV':stats['threshold'],
            'pooled_median_uV':stats['pooled_median'],'pooled_mean_uV':stats['pooled_mean'],
            'mean_absolute_deviation_uV':stats['mean_absolute_deviation'],
            'pooled_samples':stats['sample_count'],'peak_q':q,'peak_bandwidth_hz':50./q,
            'peak_mode':mode,'deviation':deviation,'threshold_multiplier':multiplier,
            'definition':'metric=mean(abs(50 Hz peak-filter output)); threshold=pooled median + multiplier*mean absolute deviation about the configured center',
            'scope':'All samples of the explicitly selected unreferenced neuronal contacts, calibrated to uV; no subsampling or sample trimming.',
            'peak_initialization':'Causal mode uses zero initial state; zero_phase mode uses scipy.signal.filtfilt default padding.',
            'source_edf':str(path),'rejected_contacts':[c['label'] for c in channels if c['rejected']]}
    finally:
        del pool
        del raw
        gc.collect()
        scratch.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    request_path,output_path=Path(args.request).resolve(),Path(args.output).resolve()
    request=json.loads(request_path.read_text(encoding='utf-8-sig'))
    if output_path in (request_path,Path(request['edf_path']).resolve()):
        raise ValueError('QC output must not replace the EDF or request file.')
    report=screen_edf(request)
    output_path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
