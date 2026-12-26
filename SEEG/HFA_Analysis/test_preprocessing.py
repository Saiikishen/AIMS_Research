"""Synthetic behavioral checks; no EDF or patient data are read."""
import unittest
import numpy as np
from scipy import signal
if __package__:
    from .preprocessing import line_noise_screen, preprocess_signal, pooled_line_noise_threshold
else:
    from preprocessing import line_noise_screen, preprocess_signal, pooled_line_noise_threshold


class PreprocessingTests(unittest.TestCase):
    def screen(self, x, labels=None, **kw):
        args=dict(q=30,peak_mode='causal',deviation_definition='mean_about_mean')
        args.update(kw)
        return line_noise_screen(x,labels or [f'A{i+1}' for i in range(len(x))],1000,**args)

    def prep(self,x,fs=2048,**kw):
        args=dict(target_fs=1024,low_hz=.5,high_hz=300,filter_order=4,notch_q=30,
                  analysis_bands=[[50,150],[150,256]])
        args.update(kw)
        return preprocess_signal(x,fs,**args)

    def test_peak_selectivity_and_no_input_mutation(self):
        t=np.arange(10000)/1000
        x=np.array([np.sin(2*np.pi*50*t),np.sin(2*np.pi*120*t)])
        before=x.copy();r=self.screen(x)
        self.assertGreater(r.metrics[0],30*r.metrics[1])
        np.testing.assert_array_equal(x,before)
        self.assertEqual(len(r.settings['b']),3)

    def test_noisy_contact_rejection(self):
        t=np.arange(10000)/1000
        x=np.array([(1 if i<39 else 100)*np.sin(2*np.pi*50*t) for i in range(40)])
        r=self.screen(x)
        self.assertEqual(r.rejected,('A40',));self.assertEqual(len(r.retained),39)

    def test_exact_deviation_and_phase_contract(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(3,3000));x[2,100:130]+=30
        for mode in ['causal','zero_phase']:
            b,a=signal.iirpeak(50,30,fs=1000)
            filt=signal.lfilter(b,a,x,axis=-1) if mode=='causal' else signal.filtfilt(b,a,x,axis=-1)
            pool=abs(filt)
            for definition,center in [('mean_about_mean',pool.mean()),('mean_about_median',np.median(pool))]:
                r=self.screen(x,peak_mode=mode,deviation_definition=definition)
                np.testing.assert_allclose(r.metrics,pool.mean(axis=1))
                self.assertAlmostEqual(r.mean_absolute_deviation,np.mean(abs(pool-center)))
                self.assertAlmostEqual(r.threshold,np.median(pool)+10*np.mean(abs(pool-center)))
                self.assertNotAlmostEqual(r.mean_absolute_deviation,np.median(abs(pool-np.median(pool))),places=5)

    def test_empty_retention_report_is_explicit(self):
        x=np.tile(np.random.default_rng(5).normal(size=100000),(2,1))
        r=self.screen(x,cutoff_multiplier=0)
        self.assertTrue(r.all_rejected);self.assertEqual(r.retained,())

    def test_harmonics_removed_off_frequency_preserved_signed(self):
        fs=2048;t=np.arange(fs*20)/fs
        x=sum(np.sin(2*np.pi*f*t) for f in [50,100,150,180])
        result=self.prep(x);y=result.values[1024*3:-1024*3]
        ft=np.arange(len(y))/1024
        def amp(f):return 2*abs(np.sum(y*np.exp(-2j*np.pi*f*ft)))/len(y)
        self.assertGreater(amp(180),.85)
        for f in [50,100,150]:self.assertLess(amp(f),.01)
        self.assertGreater(y.max(),.5);self.assertLess(y.min(),-.5)
        self.assertEqual(result.settings['notch_hz'],list(range(50,512,50)))
        self.assertFalse(result.settings['rectified'])

    def test_anti_alias_and_original_clock(self):
        fs=2048;t=np.arange(fs*20)/fs;x=np.sin(2*np.pi*600*t)
        result=self.prep(x,high_hz=None,start_time_s=.383)
        y=result.values[3072:-3072];tt=np.arange(len(y))/1024
        aliased_amplitude=2*abs(np.sum(y*np.exp(-2j*np.pi*424*tt)))/len(y)
        self.assertLess(aliased_amplitude,.01)
        self.assertEqual(len(result.values),len(x)//2)
        self.assertEqual(result.start_time_s,.383);self.assertEqual(result.sample_rate_hz,1024)

    def test_frequency_compatibility_guards(self):
        x=np.ones(5000)
        with self.assertRaises(ValueError):self.prep(x,target_fs=400,high_hz=195)
        with self.assertRaises(ValueError):self.prep(x,target_fs=1024,high_hz=195)
        with self.assertRaises(ValueError):self.prep(x,target_fs=512,high_hz=None)
        with self.assertRaises(ValueError):self.prep(x,fs=512,target_fs=1024)
        # Native Nyquist is mathematically retained, but explicitly identified.
        r=self.prep(x,fs=512,target_fs=None,high_hz=None)
        self.assertTrue(r.settings['native_nyquist_included'])

    def test_user_400_hz_profile_and_fractional_resampling(self):
        for fs,up,down in [(2048,25,128),(512,25,32)]:
            t=np.arange(fs*5)/fs;x=np.sin(2*np.pi*80*t)
            r=self.prep(x,fs=fs,target_fs=400,high_hz=195,
                        analysis_bands=[[50,150],[150,195]])
            self.assertEqual(r.sample_rate_hz,400)
            self.assertEqual(len(r.values),2000)
            self.assertEqual(r.settings['resample_up'],up)
            self.assertEqual(r.settings['resample_down'],down)
            self.assertEqual(r.settings['notch_hz'],[50,100,150])

    def test_exact_chunked_pooled_threshold(self):
        original=np.array([0.,.1,1.,40.,2.,3.,3.,5.,100.])
        for kind,center in [('mean_about_mean',original.mean()),('mean_about_median',np.median(original))]:
            scratch=original.copy()
            r=pooled_line_noise_threshold(scratch,deviation_definition=kind,
                                          overwrite_input=True,chunk_samples=2)
            self.assertAlmostEqual(r['threshold'],np.median(original)+10*np.mean(abs(original-center)))
            np.testing.assert_array_equal(np.sort(scratch),np.sort(original))

    def test_bad_inputs(self):
        for x in [np.ones(20),np.array([[np.nan]*20]),np.ones((2,30))*1j]:
            with self.assertRaises(ValueError):self.screen(x)
        with self.assertRaises(ValueError):self.screen(np.ones((2,30)),labels=['DC1','A1'])
        with self.assertRaises(ValueError):self.screen(np.ones((2,30)),labels=['A1','a1'])
        with self.assertRaises(MemoryError):self.screen(np.ones((2,30)),max_working_bytes=1)
        with self.assertRaises(ValueError):self.screen(np.ones((2,30)),q=0)
        with self.assertRaises(ValueError):self.screen(np.ones((2,30)),deviation_definition='median_abs')
        with self.assertRaises(ValueError):self.prep(np.array([np.nan]*100))
        with self.assertRaises(ValueError):self.prep(np.ones(5000),analysis_bands=[[150,50]])


if __name__=='__main__':
    unittest.main()
