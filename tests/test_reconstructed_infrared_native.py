"""Native IR additions: band skip, resolved targets, sun, contributors,
track-rate setting and the native aircraft signature structure.

Fixtures are synthetic and declared here; no weapon performance is fitted.
"""
import copy
import math
import unittest

from aim120_model.public_api import simulate
from aim120_model.reconstructed import load_profile
from aim120_model.reconstructed.aircraft_infrared import (
    AircraftEngineState, NativeAircraftInfraredSignature, native_temperature_ratio, T0_K, MACH_HEATING)
from aim120_model.atmosphere import StandardAtmosphere
from aim120_model.reconstructed.infrared import (
    C0, InfraredSeeker, UNLIMITED_TRACK_RATE_RADS)
from aim120_model.reconstructed.types import BodyState, SceneSnapshot, SignalSource


MISSILE = BodyState((0., 0., 0.), (300., 0., 0.))


def seeker(settings=None, **values):
    optical = dict(fov=20., angleMax=40., lockAngleMax=20., rateMax=100.,
                   rangeBand0=1000., rangeBand1=1000., rangeBand2=1000.,
                   rangeMax=10000., prolongationTimeMax=.2,
                   filterAlpha=1., filterBetta=1.)
    optical.update(values)
    return InfraredSeeker({'guidance': {'opticalSeeker': optical}}, settings=settings)


def at(azimuth, distance=1000.):
    a = math.radians(azimuth)
    return (distance*math.cos(a), 0., distance*math.sin(a))


def scene(azimuth=0., emission=None, flares=(), **extra):
    target = BodyState(at(azimuth), (0., 0., 0.))
    return SceneSnapshot(target, target_ir={0: 10.} if emission is None else emission,
                         flares=tuple(flares), **extra)


def source(name, azimuth, strength, band=2):
    return SignalSource(name, at(azimuth), (0., 0., 0.), {band: strength})


def sun(elevation, azimuth=0.):
    e, a = math.radians(elevation), math.radians(azimuth)
    return (math.cos(e)*math.cos(a), math.sin(e), math.cos(e)*math.sin(a))


def azimuth_deg(measurement):
    return math.degrees(math.atan2(measurement.direction[2], measurement.direction[0]))


class TestBandSkipAndTrackRate(unittest.TestCase):
    def test_band_below_native_sensitivity_threshold_sees_nothing(self):
        ir = seeker(rangeBand7=0.)
        assert 7 in ir.raw_weights and 7 not in ir.band_weights
        dark = ir.update(0., .01, MISSILE, scene(emission={7: 1e9}))
        assert not dark.valid and dark.metadata['visible_identities'] == ()
        # max(1,R^2)/C0 >= 5e-5  <=>  R^2 >= ~1.2017
        assert 7 in seeker(rangeBand7=1.1).band_weights
        assert 7 not in seeker(rangeBand7=1.09).band_weights

    def test_track_rate_limit_follows_difficulty(self):
        sim = seeker(rateMax=1.)
        realistic = seeker(settings={'difficulty': 'realistic'}, rateMax=1.)
        for ir in (sim, realistic):
            ir.update(0., .01, MISSILE, scene())
        limited = sim.update(.01, .01, MISSILE, scene(1.))
        free = realistic.update(.01, .01, MISSILE, scene(1.))
        assert 0 < azimuth_deg(limited) <= .010001
        assert azimuth_deg(free) > .99
        assert free.metadata['track_rate_limit_rads'] == UNLIMITED_TRACK_RATE_RADS
        assert free.metadata['settings'] == {'limit_track_rate': False}
        with self.assertRaises(ValueError):
            seeker(settings={'limit_track_rate': 'yes'})
        with self.assertRaises(ValueError):
            seeker(settings={'difficulty': 'hard'})


class TestResolvedTargets(unittest.TestCase):
    common = dict(gateWidth=.5, bandMaskToReject=4, rejectionReactionTime=0.)

    def locked(self, resolution):
        ir = seeker(targetsResolution=resolution, **self.common)
        first = ir.update(0., .01, MISSILE, scene())
        self.assertAlmostEqual(first.metadata['gate_sine'], math.sin(math.radians(.25)))
        return ir

    def test_nearest_clean_cluster_reacquires_where_unresolved_seeker_rejects(self):
        observed = scene(.6, flares=[source('flare', 3., 100.)])
        unresolved = self.locked(False).update(.01, .01, MISSILE, observed)
        assert unresolved.mode == 'suspended'
        assert unresolved.metadata['selected_set'] == 'outside'
        resolved = self.locked(True).update(.01, .01, MISSILE, observed)
        assert resolved.fresh and resolved.metadata['selected_set'] == 'outside'
        assert resolved.metadata['clusters'] == 2
        assert resolved.metadata['chosen_cluster_size'] == 1
        assert resolved.metadata['rejected_signal'] == 0.
        assert resolved.metadata['contributors'] == (('target', 1.),)

    def test_nearest_cluster_is_chosen_even_when_it_is_a_flare(self):
        observed = scene(3., flares=[source('flare', .6, 100.)])
        result = self.locked(True).update(.01, .01, MISSILE, observed)
        assert result.mode == 'suspended' and result.metadata['clusters'] == 2

    def test_flare_within_edge_gap_merges_into_the_target_cluster(self):
        observed = scene(.6, flares=[source('flare', .75, 100.)])
        result = self.locked(True).update(.01, .01, MISSILE, observed)
        assert result.metadata['clusters'] == 1
        assert result.metadata['chosen_cluster_size'] == 2
        assert result.mode == 'suspended'

    def test_extent_enters_the_gate_and_the_merge_gap(self):
        ir = seeker(gateWidth=.5)
        measured = ir.update(0., .01, MISSILE, scene(target_ir_extent_m=20.))
        self.assertAlmostEqual(measured.metadata['gate_sine'], .01)
        # Separated centres, but 30 m extents close the edge gap at 1000 m.
        ir = self.locked(True)
        flare = SignalSource('flare', at(2.), (0., 0., 0.), {2: 100.}, ir_extent_m=30.)
        result = ir.update(.01, .01, MISSILE, scene(.6, flares=[flare], target_ir_extent_m=30.))
        assert result.metadata['clusters'] == 1


class TestSun(unittest.TestCase):
    optics = dict(fov=5., rangeBand2=9000., minAngleToSun=10.)

    def test_constants_come_from_gameplay_resource(self):
        ir = seeker(**self.optics)
        assert ir.sun_mult == .0001 and ir.sun_mask == 4 and ir.sun_band == 2

    def test_signal_is_range_free_and_reaches_inclusion_at_min_angle(self):
        inside = seeker(**self.optics).update(0., .01, MISSILE, scene(emission={}, sun_direction=sun(1.)))
        self.assertAlmostEqual(inside.metadata['sun_signal'], .0001*9000.**2, places=6)
        edge = seeker(**self.optics).update(0., .01, MISSILE, scene(emission={}, sun_direction=sun(10.5)))
        self.assertAlmostEqual(edge.metadata['sun_signal'], .1, places=3)
        for hidden in (dict(sun_direction=sun(-1.)), dict(sun_direction=sun(1., 180.)),
                       dict(sun_direction=sun(1.), sun_visible=False), dict(sun_direction=sun(40.))):
            result = seeker(**self.optics).update(0., .01, MISSILE, scene(emission={}, **hidden))
            assert result.metadata['sun_signal'] == 0.

    def test_masked_seeker_is_blinded_and_unmasked_seeker_takes_the_sun(self):
        blind = seeker(bandMaskToReject=4, **self.optics).update(
            0., .01, MISSILE, scene(emission={}, sun_direction=sun(1.)))
        assert not blind.valid and blind.metadata['reason'] == 'irccm_rejection'
        taken = seeker(**self.optics).update(0., .01, MISSILE, scene(emission={}, sun_direction=sun(1.)))
        assert taken.valid and taken.fresh
        self.assertAlmostEqual(math.degrees(math.asin(taken.direction[1])), 1., places=6)
        assert taken.metadata['contributors'] == ()

    def test_out_of_gate_sun_only_acts_through_the_outside_set(self):
        ir = seeker(gateWidth=.5, bandMaskToReject=4, rejectionReactionTime=0., **self.optics)
        ir.update(0., .01, MISSILE, scene())
        tracked = ir.update(.01, .01, MISSILE, scene(sun_direction=sun(4.)))
        assert tracked.fresh and tracked.metadata['selected_set'] == 'gate'
        assert tracked.metadata['sun_signal'] > .1 and not tracked.metadata['sun_in_gate']
        slipped = ir.update(.02, .01, MISSILE, scene(.6, sun_direction=sun(4.)))
        assert slipped.mode == 'suspended' and slipped.metadata['selected_set'] == 'outside'


class TestContributors(unittest.TestCase):
    def test_shares_of_selected_set_and_eight_entry_cap(self):
        measured = seeker().update(0., .01, MISSILE, scene(
            emission={0: 6.}, flares=[source('f', .5, 2., 0), source('g', -.5, 2., 0)]))
        shares = dict(measured.metadata['contributors'])
        self.assertAlmostEqual(shares['target'], .6)
        self.assertAlmostEqual(sum(shares.values()), 1.)
        assert measured.metadata['contributors'][0][0] == 'target'
        crowded = seeker().update(0., .01, MISSILE, scene(
            flares=[source('f%d' % i, .1*i, 1., 0) for i in range(12)]))
        assert len(crowded.metadata['contributors']) == 8

    def test_rejected_measurement_writes_no_contributors(self):
        ir = seeker(bandMaskToReject=4, rejectionReactionTime=0.)
        result = ir.update(0., .01, MISSILE, scene(flares=[source('flare', .5, 100.)]))
        assert not result.fresh and result.metadata['contributors'] == ()


class TestNativeAircraftSignature(unittest.TestCase):
    def producer(self, **kwargs):
        return NativeAircraftInfraredSignature('f_15e', engine_state=AircraftEngineState(1., True, True), **kwargs)

    def test_temperature_polynomial(self):
        assert native_temperature_ratio(0.) == 1.
        self.assertAlmostEqual(native_temperature_ratio(8000.), .8188, places=4)
        assert native_temperature_ratio(20000.) == native_temperature_ratio(18300.)

    def test_bands_are_intensity_over_c0_with_span_length_airframe(self):
        sig = self.producer()
        target = BodyState((0., 8000., 0.), (277., 0., 0.))
        behind = BodyState((-5000., 8000., 0.), (300., 0., 0.))
        c = sig.components(0., target, behind)
        for band, key in ((0, 'engine_brightness'), (1, 'airframe_brightness'), (7, 'afterburner_brightness')):
            self.assertAlmostEqual(c['bands'][band], c[key]/C0)
        mach = 277./StandardAtmosphere().sample(8000.).speed_of_sound_mps
        heat = native_temperature_ratio(8000.)*(1+MACH_HEATING*mach**2)/(1+MACH_HEATING*.8**2)
        expected = 200.*13.06*19.4*heat**10*2.4
        self.assertAlmostEqual(c['airframe_brightness'], expected, delta=1e-9*expected)
        assert sig.provenance['kind'] == 'native_structure_producer'
        assert T0_K == 288.1600036621094

    def test_aspect_knots_and_type3_afterburner_split(self):
        sig = self.producer()
        target = BodyState((0., 8000., 0.), (277., 0., 0.))
        rear = sig.components(0., target, BodyState((-5000., 8000., 0.), (0., 0., 0.)))
        front = sig.components(0., target, BodyState((5000., 8000., 0.), (0., 0., 0.)))
        self.assertAlmostEqual(front['engine_brightness']/rear['engine_brightness'], .0006)
        self.assertAlmostEqual(front['afterburner_brightness']/rear['afterburner_brightness'], .05)
        assert rear['afterburner_brightness'] > 0
        other = self.producer(afterburner_type=2).components(0., target, BodyState((-5000., 8000., 0.), (0., 0., 0.)))
        assert other['afterburner_brightness'] == 0.
        increment = rear['afterburner_brightness']/4.5
        self.assertAlmostEqual(other['engine_brightness'], rear['engine_brightness']+increment)
        with self.assertRaises(ValueError):
            self.producer(afterburner_type='3')


class TestRuntimeWiring(unittest.TestCase):
    def scenario(self):
        return dict(launch_speed_kmh=1080., launch_altitude_m=1000., launch_pitch_deg=0., launch_heading_deg=0.,
                    target_speed_kmh=360., target_altitude_m=1000., initial_distance_m=2000., target_azimuth_deg=0.,
                    target_heading_deg=0., target_vertical_heading_deg=0., target_constant_turn_g=0.,
                    max_simulation_time_s=.2, observation_mode='sensor_track', loft_enabled=False,
                    target_aircraft='f_15e', infrared_source='native_fm_structure',
                    target_engine=dict(throttle=1., afterburner=True, running=True))

    def test_native_fm_structure_source_sun_and_settings_reach_the_seeker(self):
        s = self.scenario()
        # Sun 30 deg above the line of sight: outside FOV and minAngleToSun.
        s.update(sun_direction=sun(30.), ir_seeker_settings={'difficulty': 'realistic'})
        result = simulate(load_profile('us_aim9m_sidewinder'), copy.deepcopy(s))
        assert result['model']['thermal_source']['kind'] == 'native_structure_producer'
        assert any(row['measurement_fresh'] for row in result['samples'])
        # Sun ~1.1 deg above the target, inside the AIM-9M FOV: band 2 is in
        # its bandMaskToReject, so the seeker never accepts a measurement.
        blinded = copy.deepcopy(s)
        blinded['sun_direction'] = [1., .02, 0.]
        result = simulate(load_profile('us_aim9m_sidewinder'), blinded)
        assert not any(row['measurement_fresh'] for row in result['samples'])
        bad = copy.deepcopy(s)
        bad['sun_direction'] = [0., 0., 0.]
        with self.assertRaises(Exception):
            simulate(load_profile('us_aim9m_sidewinder'), bad)


if __name__ == '__main__':
    unittest.main()
