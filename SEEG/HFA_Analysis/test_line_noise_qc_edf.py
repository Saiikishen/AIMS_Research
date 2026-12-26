import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from SEEG.HFA_Analysis.line_noise_qc_edf import screen_edf
from SEEG.HFA_Analysis.preprocessing import line_noise_screen


def write_test_edf(path,labels,values,fs=400):
    """Small classic EDF with identity uV calibration, used only for tests."""
    ns=len(labels);records=values.shape[1]//fs;header_bytes=256+256*ns
    def field(value,width):return str(value).encode('ascii').ljust(width,b' ')
    header=b''.join([field('0',8),field('test',80),field('test',80),field('01.01.26',8),
        field('00.00.00',8),field(header_bytes,8),field('',44),field(records,8),field(1,8),field(ns,4)])
    columns=[labels,['']*ns,['uV']*ns,[-32768]*ns,[32767]*ns,[-32768]*ns,[32767]*ns,['']*ns,[fs]*ns,['']*ns]
    for width,column in zip([16,80,8,8,8,8,8,80,8,32],columns):header+=b''.join(field(v,width) for v in column)
    assert len(header)==header_bytes
    with path.open('wb') as stream:
        stream.write(header)
        stream.write(values.astype('<i2').reshape(ns,records,fs).transpose(1,0,2).tobytes())


class TestEDFScreen(unittest.TestCase):
    def test_exact_streamed_threshold_and_source_unchanged(self):
        fs=400;t=np.arange(12*fs)/fs;names=[f'A{i}' for i in range(1,34)]
        x=np.array([10*np.sin(2*np.pi*50*t)+7*np.sin(2*np.pi*80*t) for _ in names])
        x[16]=10000*np.sin(2*np.pi*50*t)+7*np.sin(2*np.pi*80*t)
        x=np.rint(x)
        dc=20000*(np.mod(t,1)<.05)
        with tempfile.TemporaryDirectory(prefix='test_seeg_qc_') as temporary:
            folder=Path(temporary);path=folder/'recording.edf'
            write_test_edf(path,names+['DC1'],np.vstack([x,dc]),fs)
            before=hashlib.sha256(path.read_bytes()).hexdigest()
            request={'edf_path':str(path),'labels':names,'peak_q':30,'peak_mode':'causal',
                'deviation':'mean_about_mean','threshold_multiplier':10,'work_dir':str(folder)}
            report=screen_edf(request)
            expected=line_noise_screen(x,names,fs,q=30,peak_mode='causal',deviation_definition='mean_about_mean')
            np.testing.assert_allclose([c['metric_uV'] for c in report['channels']],expected.metrics,rtol=1e-13)
            self.assertAlmostEqual(report['threshold_uV'],expected.threshold,places=10)
            self.assertEqual(report['rejected_contacts'],['A17'])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),before)
            self.assertFalse(list(folder.glob('seeg_line_noise_*.bin')))
            request_path=folder/'QC request.json';output=folder/'QC result.json'
            request_path.write_text(json.dumps(request))
            subprocess.run([sys.executable,str(Path(__file__).with_name('line_noise_qc_edf.py')),
                '--request',str(request_path),'--output',str(output)],check=True,capture_output=True,text=True)
            self.assertEqual(json.loads(output.read_text())['rejected_contacts'],['A17'])
            with self.assertRaisesRegex(ValueError,'auxiliary'):
                screen_edf({**request,'labels':['DC1']})


if __name__=='__main__':unittest.main()
