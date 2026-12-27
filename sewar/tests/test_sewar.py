from .tester import Tester
import sewar
import numpy as np

class TestMse(Tester):
	def test_color(self):
		mse = sewar.mse(self.read('clr'),self.read('clr'))
		self.assertTrue(mse == 0.0)

	def test_gray(self):
		mse = sewar.mse(self.read('gry'),self.read('gry'))
		self.assertTrue(mse == 0.0)

	def test_color_noise(self):
		mse = sewar.mse(self.read('clr'),self.read('clr_noise'))
		print (mse)
		self.assertTrue(abs(mse - 2391.465875) < self.eps)

	def test_gray_noise(self):
		mse = sewar.mse(self.read('gry'),self.read('gry_noise'))
		self.assertTrue(abs(mse - 2025.913940) < self.eps)

	def test_color_const(self):
		mse = sewar.mse(self.read('clr'),self.read('clr_const'))
		self.assertTrue(abs(mse - 2302.953958) < self.eps)

	def test_gray_const(self):
		mse = sewar.mse(self.read('gry'),self.read('gry_const'))
		self.assertTrue(abs(mse - 2016.476768) < self.eps)

class Testpsnr(Tester):
	def test_color(self):
		psnr = sewar.psnr(self.read('clr'),self.read('clr'))
		self.assertTrue(psnr == np.inf)

	def test_gray(self):
		psnr = sewar.psnr(self.read('gry'),self.read('gry'))
		self.assertTrue(psnr == np.inf)

	def test_color_noise(self):
		psnr = sewar.psnr(self.read('clr'),self.read('clr_noise'))
		print (psnr)
		self.assertTrue(abs(psnr - 14.344162) < self.eps)

	def test_gray_noise(self):
		psnr = sewar.psnr(self.read('gry'),self.read('gry_noise'))
		self.assertTrue(abs(psnr - 15.064594) < self.eps)

	def test_color_const(self):
		psnr = sewar.psnr(self.read('clr'),self.read('clr_const'))
		self.assertTrue(abs(psnr - 14.507951) < self.eps)

	def test_gray_const(self):
		psnr = sewar.psnr(self.read('gry'),self.read('gry_const'))
		self.assertTrue(abs(psnr - 15.084871) < self.eps)

class TestFloatRange(Tester):
	def test_psnr_float_default_and_explicit_ranges(self):
		gt = np.zeros((32, 32), dtype=np.float32)
		p = np.full((32, 32), 0.1, dtype=np.float32)
		self.assertAlmostEqual(sewar.psnr(gt, p), 20.0, delta=1e-6)
		self.assertAlmostEqual(
			sewar.psnr(gt, p, MAX=255), 10.0*np.log10(255**2/0.01), delta=1e-6)

	def test_ssim_accepts_float_images_without_max(self):
		gt = np.zeros((32, 32), dtype=np.float32)
		p = gt.copy()
		p[8:24, 8:24] = 0.5
		ssim_value, cs_value = sewar.ssim(gt, p)
		self.assertTrue(np.isfinite(ssim_value))
		self.assertTrue(np.isfinite(cs_value))

	def test_msssim_accepts_float_images_without_max(self):
		gt = np.zeros((32, 32), dtype=np.float32)
		p = gt.copy()
		p[8:24, 8:24] = 0.5
		result = sewar.msssim(gt, p, weights=[1.0])
		self.assertTrue(np.isfinite(result))

class TestSsim(Tester):
	def test_color(self):
		ssim,_ = sewar.ssim(self.read('clr'),self.read('clr'),ws=11)
		self.assertTrue(ssim == 1.)

	def test_gray(self):
		ssim,_ = sewar.ssim(self.read('gry'),self.read('gry'),ws=11)
		self.assertTrue(ssim == 1.)

	def test_color_noise(self):
		ssim,_ = sewar.ssim(self.read('clr'),self.read('clr_noise'),ws=11)
		print (ssim)
		self.assertTrue(abs(ssim - 0.168002) < self.eps)

	def test_gray_noise(self):
		ssim,_ = sewar.ssim(self.read('gry'),self.read('gry_noise'),ws=11)
		print (ssim)
		self.assertTrue(abs(ssim - 0.202271) < self.eps)

	def test_color_const(self):
		ssim,_ = sewar.ssim(self.read('clr'),self.read('clr_const'),ws=11)
		print (ssim)
		self.assertTrue(abs(ssim - 0.895863) < self.eps)

	def test_gray_const(self):
		ssim,_ = sewar.ssim(self.read('gry'),self.read('gry_const'),ws=11)
		print (ssim)
		self.assertTrue(abs(ssim - 0.926078) < self.eps)


class TestRmse(Tester):
	def test_color(self):
		rmse = sewar.rmse(self.read('clr'),self.read('clr'))
		self.assertTrue(rmse == 0)

	def test_gray(self):
		rmse = sewar.rmse(self.read('gry'),self.read('gry'))
		self.assertTrue(rmse == 0)

	def test_color_sw(self):
		rmse,_ = sewar.rmse_sw(self.read('clr'),self.read('clr'))
		self.assertTrue(rmse == 0)

	def test_gray_sw(self):
		rmse,_ = sewar.rmse_sw(self.read('gry'),self.read('gry'))
		self.assertTrue(rmse == 0)

	def test_compare_rmse(self):
		rmse = sewar.rmse(self.read('gry'),self.read('gry_const'))
		rmse_sw,_ = sewar.rmse_sw(self.read('gry'),self.read('gry_const'),ws=510)
		print(rmse,rmse_sw)
		self.assertTrue(abs(rmse - rmse_sw) < self.eps)

class TestErgas(Tester):
	def test_color(self):
		ergas = sewar.ergas(self.read('clr'),self.read('clr'))
		self.assertTrue(ergas == 0)

	def test_color_noise(self):
		ergas = sewar.ergas(self.read('clr'),self.read('clr_noise'))
		self.assertTrue(abs(ergas - 10.6068) < self.eps)

	def test_gray(self):
		ergas = sewar.ergas(self.read('gry'),self.read('gry'))
		self.assertTrue(ergas == 0)

class TestScc(Tester):
	def test_color(self):
		scc = sewar.scc(self.read('clr'),self.read('clr'))
		self.assertTrue(scc == 1)

	def test_gray(self):
		scc = sewar.scc(self.read('gry'),self.read('gry'))
		self.assertTrue(scc == 1)

class TestRase(Tester):
	def test_color(self):
		rase = sewar.rase(self.read('clr'),self.read('clr'))
		self.assertTrue(rase == 0)

	def test_gray(self):
		rase = sewar.rase(self.read('gry'),self.read('gry'))
		self.assertTrue(rase == 0)

	def test_nonzero_error_uses_spatial_per_band_means(self):
		band_means = np.array([50., 100., 200.])
		band_errors = np.array([10., 20., 30.])
		gt = np.ones((32, 32, 3)) * band_means
		p = gt + band_errors

		expected = 100. * np.sqrt(np.mean(band_errors**2)) / np.mean(band_means)
		self.assertAlmostEqual(sewar.rase(gt, p), expected)

	def test_zero_gt_no_division_by_zero(self):
		# When GT has zero mean, the old code divided by zero producing NaN/inf.
		# The fix should return 0.0 for those windows instead.
		gt = np.zeros((64, 64, 3), dtype=np.uint8)
		p = np.full((64, 64, 3), 128, dtype=np.uint8)
		result = sewar.rase(gt, p)
		self.assertFalse(np.isnan(result), "rase returned NaN for zero-mean GT")
		self.assertFalse(np.isinf(result), "rase returned inf for zero-mean GT")
		self.assertEqual(result, 0.0)

	def test_partial_zero_gt_is_finite(self):
		# GT where only part of the image has zero mean — result must be finite.
		gt = np.zeros((64, 64, 3), dtype=np.uint8)
		gt[32:, 32:, :] = 100
		p = np.full((64, 64, 3), 128, dtype=np.uint8)
		result = sewar.rase(gt, p)
		self.assertFalse(np.isnan(result), "rase returned NaN for partial zero-mean GT")
		self.assertFalse(np.isinf(result), "rase returned inf for partial zero-mean GT")

class TestSam(Tester):
	def test_color(self):
		sam = sewar.sam(self.read('clr'),self.read('clr'))
		self.assertTrue(sam < self.eps)

	def test_gray(self):
		sam = sewar.sam(self.read('gry'),self.read('gry'))
		self.assertTrue(sam < self.eps)

	def test_pixelwise_spectral_angles(self):
		gt = np.array([[[1., 0.], [0., 1.], [1., 1.]]])
		p = np.array([[[1., 0.], [1., 0.], [0., 1.]]])
		self.assertAlmostEqual(sewar.sam(gt, p), np.pi / 4)

	def test_zero_norm_spectra_are_excluded(self):
		gt = np.array([[[1., 0.], [0., 0.]]])
		p = np.array([[[0., 1.], [1., 0.]]])
		self.assertAlmostEqual(sewar.sam(gt, p), np.pi / 2)

	def test_all_zero_norm_spectra_return_nan(self):
		gt = np.zeros((1, 2, 3))
		p = np.zeros((1, 2, 3))
		self.assertTrue(np.isnan(sewar.sam(gt, p)))

class TestMsssim(Tester):
	def test_constant_bands_are_downsampled_independently(self):
		for channels in (2, 3, 4):
			gt = np.zeros((8, 10, channels), dtype=np.float64)
			expected_ssim = (channels - 1 + 0.01**2 / (1 + 0.01**2)) / channels
			for band in (0, channels - 1):
				with self.subTest(channels=channels, band=band):
					p = gt.copy()
					p[:, :, band] = 1
					self.assertAlmostEqual(
						sewar.msssim(gt, p, weights=[0.5, 0.5], ws=1, MAX=1),
						expected_ssim**0.5, places=12)

	def test_channel_permutation_does_not_change_score(self):
		rng = np.random.default_rng(0)
		gt = rng.uniform(0.05, 0.95, (24, 32, 3))
		p = np.clip(gt + rng.uniform(-0.05, 0.05, gt.shape), 0, 1)
		kwargs = dict(weights=[0.4, 0.6], ws=3, MAX=1)
		expected = sewar.msssim(gt, p, **kwargs)
		for order in ([2, 0, 1], [1, 2, 0]):
			with self.subTest(order=order):
				self.assertAlmostEqual(
					sewar.msssim(gt[:, :, order], p[:, :, order], **kwargs),
					expected, places=12)

	def test_repeated_grayscale_channels_preserve_score(self):
		gt = np.linspace(0, 1, 25 * 33).reshape(25, 33)
		p = np.clip(gt + 0.05 * np.sin(np.indices(gt.shape).sum(axis=0)), 0, 1)
		kwargs = dict(weights=[0.2, 0.3, 0.5], ws=5, MAX=1)
		expected = sewar.msssim(gt, p, **kwargs)
		for channels in (1, 3, 4):
			with self.subTest(channels=channels):
				self.assertAlmostEqual(sewar.msssim(
					np.repeat(gt[:, :, None], channels, axis=2),
					np.repeat(p[:, :, None], channels, axis=2), **kwargs),
					expected, places=12)

	def test_color(self):
		msssim = sewar.msssim(self.read('clr'),self.read('clr'))
		self.assertTrue(msssim == 1)

	def test_gray(self):
		msssim = sewar.msssim(self.read('gry'),self.read('gry'))
		self.assertTrue(msssim == 1)

	def test_against_matlab(self):
		msssim = sewar.msssim(self.read('gry'),self.read('gry_noise'))
		print (msssim)
		self.assertTrue(abs(0.631429952770791-msssim)<self.eps)

	def test_custom_window_size_is_used(self):
		rng = np.random.default_rng(1)
		gt = rng.integers(0, 256, (64, 64), dtype=np.uint8)
		p = gt.copy()
		p[24:40, 24:40] = 255 - p[24:40, 24:40]
		ws = 9
		fltr_specs = dict(fltr=sewar.full_ref.Filter.GAUSSIAN, sigma=1.5, ws=ws)

		expected, _ = sewar.ssim(gt, p, ws=ws, fltr_specs=fltr_specs)
		self.assertAlmostEqual(
			sewar.msssim(gt, p, weights=[1.0], ws=ws), expected)

	def test_image_smaller_than_window_raises(self):
		image = np.zeros((8, 8), dtype=np.uint8)
		with self.assertRaisesRegex(ValueError, 'at least ws=9'):
			sewar.msssim(image, image, weights=[1.0], ws=9)

	def test_invalid_window_size_raises(self):
		image = np.zeros((16, 16), dtype=np.uint8)
		for ws in (0, -1, 1.5, True):
			with self.subTest(ws=ws):
				with self.assertRaisesRegex(ValueError, 'positive integer'):
					sewar.msssim(image, image, weights=[1.0], ws=ws)

	def test_wide_image(self):
		# Regression for issue #37: wide images crashed because downsampling
		# reduced the short side below the filter window size.
		rng = np.random.default_rng(0)
		a = rng.integers(0, 256, (90, 1920, 3), dtype=np.uint8)
		b = rng.integers(0, 256, (90, 1920, 3), dtype=np.uint8)
		import warnings
		with warnings.catch_warnings(record=True) as w:
			warnings.simplefilter('always')
			result = sewar.msssim(a, b)
			self.assertEqual(len(w), 1)
			self.assertIn('Reducing to', str(w[0].message))
		self.assertTrue(np.isfinite(result))

class TestNoRef(Tester):
	def test_color(self):
		d = sewar.no_ref.d_lambda(self.read('clr'),self.read('clr'))
		self.assertTrue(d == 0)

	def test_d_s_preserves_pan_mean_for_rectangular_images(self):
		pan = np.full((64, 96), 128., dtype=np.float32)
		ms = np.full((32, 48, 3), 128., dtype=np.float32)
		fused = np.full((64, 96, 3), 128., dtype=np.float32)

		self.assertAlmostEqual(sewar.no_ref.d_s(pan, ms, fused, r=2), 0.0)

class TestVIF(Tester):
	def test_color(self):
		v = sewar.full_ref.vifp(self.read('clr'),self.read('clr'))
		print(v)
		self.assertTrue((1-v)<self.eps )

	def test_gray(self):
		v = sewar.full_ref.vifp(self.read('gry'),self.read('gry'))
		self.assertTrue((1-v)<self.eps)

	def test_gray_noise(self):
		v = sewar.full_ref.vifp(self.read('gry'),self.read('gry_noise'))
		print (v)
		self.assertTrue(abs(0.120490551257006-v)<self.eps)

	def test_gray_const(self):
		v = sewar.full_ref.vifp(self.read('gry'),self.read('gry_const'))
		print (v)
		self.assertTrue(abs(0.981413452665522-v)<self.eps)


class TestQ2n(Tester):
	def test_color(self):
		v = sewar.q2n(self.read('clr'), self.read('clr'))
		self.assertAlmostEqual(v, 1.0, places=5)

	def test_color_noise(self):
		v = sewar.q2n(self.read('clr'), self.read('clr_noise'))
		print(v)
		self.assertTrue(abs(v - 0.255397) < self.eps)

	def test_gray(self):
		v = sewar.q2n(self.read('gry'), self.read('gry'))
		self.assertAlmostEqual(v, 1.0, places=5)

	def test_gray_noise(self):
		v = sewar.q2n(self.read('gry'), self.read('gry_noise'))
		print(v)
		self.assertTrue(abs(v - 0.349623) < self.eps)

	def test_gray_const(self):
		v = sewar.q2n(self.read('gry'), self.read('gry_const'))
		print(v)
		self.assertTrue(abs(v - 0.562425) < self.eps)


class TestPSNRB(Tester):
	def test_gray_noise(self):
		v = sewar.full_ref.psnrb(self.read('gry'),self.read('gry_noise'))
		print (v)
		self.assertTrue(abs(15.0646-v)<self.eps)

	def test_color_noise(self):
		v = sewar.full_ref.psnrb(self.read('clr'),self.read('clr_noise'))
		print (v)
		# Value computed for psnrb using MATLAB for the first channel of the image. 
		# There could be discrepancy in the results compared to MATLAB when using the Y channel of the image, due to scaling issues in Python vs MATLAB 
		self.assertTrue(abs(14.5881-v)<self.eps)

	def test_bef_is_independent_of_integer_dtype(self):
		rows, cols = np.indices((32, 32))
		p = (((rows // 8 + cols // 8) % 2) * 255).astype(np.uint8)
		gt = np.zeros_like(p)

		integer_bef = sewar.utils._compute_bef(p)
		float_bef = sewar.utils._compute_bef(p.astype(np.float64))
		self.assertGreater(integer_bef, 0.0)
		self.assertAlmostEqual(integer_bef, float_bef)

		integer_result = sewar.full_ref.psnrb(gt, p, MAX=255)
		float_result = sewar.full_ref.psnrb(
			gt.astype(np.float64), p.astype(np.float64), MAX=255)
		self.assertAlmostEqual(integer_result, float_result)

	def test_default_peak_uses_image_dtype_or_float_range(self):
		for dtype, value, peak in (
			(np.uint8, 1, np.iinfo(np.uint8).max),
			(np.uint16, 100, np.iinfo(np.uint16).max),
			(np.float64, 0.25, 1.0),
		):
			gt = np.zeros((32, 32), dtype=dtype)
			p = np.full((32, 32), value, dtype=dtype)
			expected = 10.0 * np.log10(peak**2 / (value**2))
			self.assertAlmostEqual(sewar.full_ref.psnrb(gt, p), expected)
