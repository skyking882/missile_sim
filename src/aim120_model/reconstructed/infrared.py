"""Causal IR point-source reconstruction; no target kinematics enter guidance.

``SceneSnapshot.target_ir`` and each flare's ``emission`` map band numbers
0..9 to *directional source signature / C0*, C0=24034.501953125. These are
emitted strengths before propagation, not irradiance at the missile. Thus a
normalized flare emission2=1 at its plateau gives (rangeBand2/range)**2.
Aircraft thermal/aspect expansion and flare age/envelope are scene producers.
``emission_profile`` below supplies the recovered finite-age additive envelope.

Recovered .86 blocks: 143FEC8B0/14332B300 (loading), 143FF2A40 (max band),
143FEE994/143FF08A1/143FF214A (gate/outside and rejection), 143FF2338
(centroid), 14332CA60/14332D010 (angular observer/prediction).
Also reconstructed from the same .86 observation function 143FEDF20 (and
cross-checked against the 2.62.0.20 dev executable, sha1 11b519d0..., where
the same constants and control flow sit at 0x3D08D20):

* band skip: 143FF2ABC/143FF2B04 ignore a band whose loaded sensitivity
  max(1,R^2)/C0 is below 5e-5, so rangeBand=0 bands see nothing;
* resolved targets (targetsResolution): 143FEEBF0 branch, out-of-gate objects
  merge into clusters at 143FEEC6A..143FEECE0 and the cluster nearest the
  predicted line of sight is the outside set (143FEFACE);
* sun: loader 143FECD95..143FECE23 (minAngleToSun), signal 143FF0AC3..
  143FF0D58, occlusion test threshold 143FF0D69, inclusion 143FEFD18 and
  143FF0600..143FF08A1 (sun pseudo range 1e9 m and size 8726535 m);
* measurement contributors: up to 8 identities with signal shares,
  143FEFCE4 and 143FF1DD3/143FF1DE1 (written only for accepted measurements);
* track-rate limit: rateMax only when the difficulty setting
  seekerLimitTrackRate is on (simulator); otherwise 10 rad/s, 14332CB41.

Propagation uses inverse square with a hard FOV boundary; native
finite-size/edge angular response, the world ray test for sun occlusion
(supplied by the scene as ``sun_visible``), sky background, sector scan and
the arcade single-unit track mode (seekerMultUnitTrack off) are not
reconstructed. This is not a historical replay reproduction.
"""
import math

from .types import SensorMeasurement


C0 = 24034.501953125
# Native constants, .86 addresses (dev 2.62.0.20 equivalents in the docstring).
BAND_SKIP_SENSITIVITY = 4.999999873689376e-05   # 143FF2ABC
UNLIMITED_TRACK_RATE_RADS = 10.                  # 14332CB41, seekerLimitTrackRate off
CLUSTER_SIZE_FACTOR = -.5                        # 143FEEC6A
NEAREST_CLUSTER_START = 2147440000.              # 143FEFACE
SUN_DISC_COS = .9999619126319885                 # 143FF0CC7, cos(0.5 deg)
SUN_DISC_SIN = .008726535364985466               # 143FF0CCF, sin(0.5 deg)
SUN_FOV_SHARPNESS = 1000000.                     # 143FF0D33
SUN_OCCLUSION_TEST_SIGNAL = .009999999776482582  # 143FF0D69
SUN_INCLUSION_SIGNAL = .10000000149011612        # 143FEFD18
SUN_PSEUDO_RANGE_M = 1000000000.                 # 143FF068A
SUN_PSEUDO_SIZE_M = 8726535.                     # 143FF069B
CONTRIBUTOR_LIMIT = 8                            # 143FEFCE4
# gameplay.blk sensorsConstants (2.59.0.27 raw resource; unchanged in
# 2.61.0.64 and 2.62.0.21). Used only when the raw resource is unavailable.
SUN_FALLBACK = {'sunInfraRedBrightnessMult': .0001, 'sunInfraRedBrightnessSourcesMask': 4}

# Getter fallback literals from .86 143FEC8B0 and 14332B300. These are
# initializer defaults, not fitted missile-performance parameters.
NATIVE_DEFAULTS = {
    'range': 4000., 'rangeMax': 10000., 'angleHalfSens': 5.,
    'gateWidth': 90., 'outGateTransparency': 0., 'bandMaskToReject': 0,
    'signalRelRejectedTreshold': .001, 'rejectionReactionTime': 0.,
    'targetsResolution': False, 'scanHalfSector': 0., 'scanPeriod': 1.,
    'boundaryTrack': False, 'mandatoryDesignationSources': False,
    'lockAngleMax': 5., 'angleMax': 20., 'rateMax': 20.,
    'filterAlpha': .8500000238418579, 'filterBetta': .20000000298023224,
    'angleGateRate': 2147440000., 'prolongationTimeMax': 1.,
    'trackResetTimeMax': 1000., 'minAngleToSun': 20.,
}

# Difficulty settings (gameparams.blk seeker{easy/medium/hard}). Only the
# flag that changes this reconstruction is exposed.
DIFFICULTY_SETTINGS = {
    'realistic': {'limit_track_rate': False},
    'simulator': {'limit_track_rate': True},
}


def _sun_constants(override=None):
    if override is not None:
        return dict(override)
    try:
        from .resources import read
        s = read('raw/gameplay.blk')['sensorsConstants']
        return {k: s[k] for k in SUN_FALLBACK}
    except (KeyError, OSError, ImportError, ValueError):
        return dict(SUN_FALLBACK)


def _add(a, b): return tuple(x+y for x, y in zip(a, b))
def _sub(a, b): return tuple(x-y for x, y in zip(a, b))
def _scale(a, s): return tuple(x*s for x in a)
def _dot(a, b): return sum(x*y for x, y in zip(a, b))
def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def _unit(a):
    length = math.sqrt(_dot(a, a))
    return _scale(a, 1/length) if length else (1., 0., 0.)
def _angle(a, b): return math.acos(max(-1., min(1., _dot(a, b))))
def _clip(x, lo, hi): return min(max(x, lo), hi)


def _rotate(q, v):
    # Body to world, XYZW. BodyState owns the unit-quaternion contract.
    t = _scale(_cross(q[:3], v), 2.)
    return _add(v, _add(_scale(t, q[3]), _cross(q[:3], t)))


def _slew(current, desired, limit):
    angle = _angle(current, desired)
    if angle <= limit or angle < 1e-12:
        return desired
    tangent = _sub(desired, _scale(current, _dot(current, desired)))
    if _dot(tangent, tangent) < 1e-20:
        reference = (0., 1., 0.) if abs(current[1]) < .9 else (0., 0., 1.)
        tangent = _cross(current, reference)
    return _unit(_add(_scale(current, math.cos(limit)),
                      _scale(_unit(tangent), math.sin(limit))))


def emission_profile(age_s, times):
    """Recovered finite-age addend, four ordered endpoints in seconds.

    A raw three-element emissionProfile [a,b,c] is passed as (0,a,b,c).
    Continuous aircraft sources do not use this finite-age envelope.
    """
    a, b, c, d = times
    if not (a <= b <= c <= d):
        raise ValueError('IR profile endpoints must be ordered')
    if age_s < a or age_s > d:
        return 0.
    if age_s < b:
        return (age_s-a)/(b-a) if b-a > 4e-19 else 0.
    if age_s <= c:
        return 1.
    return 1.-(age_s-c)/(d-c) if d-c > 4e-19 else 1.


class InfraredSeeker:
    """Persistent angular seeker; all ranges/Doppler in outputs are invalid.

    Native alpha/beta formulas use measured direction history, never source
    velocity. Initial search points along body +X. Track/hold steers only from
    the observer prediction. With no designation input this class cannot slew
    to an invisible target outside its acquisition FOV.
    """

    def __init__(self, rocket, *, defaults=None, settings=None, sun_constants=None):
        """``settings``: {'difficulty': 'realistic'|'simulator'} and/or
        {'limit_track_rate': bool}. The default keeps rateMax (simulator),
        the behaviour of earlier releases. ``sun_constants`` overrides the
        gameplay.blk sun multiplier and source mask."""
        raw = rocket.get('rocket', rocket)['guidance']['opticalSeeker']
        p = dict(NATIVE_DEFAULTS)
        p.update(defaults or {})
        p.update(raw)
        p['fov'] = raw.get('fov', p.get('fov', p['angleHalfSens']))
        if p.get('targetSignatureType', 'infraRed') != 'infraRed':
            raise NotImplementedError('This seeker implements only the infraRed signature branch')
        for key, value in p.items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError('Nonfinite optical parameter: '+key)
        for key in ('fov', 'angleMax', 'lockAngleMax', 'rateMax', 'rangeMax'):
            if p[key] <= 0:
                raise ValueError('Positive optical parameter required: '+key)
        for key in ('prolongationTimeMax', 'trackResetTimeMax', 'rejectionReactionTime',
                    'outGateTransparency', 'gateWidth', 'angleGateRate'):
            if p[key] < 0:
                raise ValueError('Nonnegative optical parameter required: '+key)
        if p['scanHalfSector'] > p['fov']/2:
            raise NotImplementedError('IR sector-search scan waveform has not been reconstructed')
        if p['boundaryTrack'] or p['mandatoryDesignationSources']:
            raise NotImplementedError('IR boundary/designation operation requires an explicit adapter')
        mask = int(p['bandMaskToReject'])
        bands = p.get('bandToReject', ())
        if isinstance(bands, int): bands = (bands,)
        for band in bands:
            if not 0 <= band <= 9:
                raise ValueError('IR rejection band must be in 0..9')
            mask |= 1 << band
        self.p, self.mask = p, mask
        # Native band0 falls back to range; other absent bands to zero. Loader
        # clamps R^2 to >=1 even for a zero raw band range.
        self.raw_weights = {k: max(1., float(p.get('rangeBand'+str(k),
                                         p['range'] if k == 0 else 0.))**2)
                            for k in range(10)}
        # 143FF2ABC: the per-object band loop skips a band whose loaded
        # sensitivity max(1,R^2)/C0 is below 5e-5 (any R below ~1.1 m).
        self.band_weights = {k: w for k, w in self.raw_weights.items()
                             if w/C0 >= BAND_SKIP_SENSITIVITY}
        self.half = math.radians(p['fov']/2)
        self.gate = math.sin(self.half)
        self.resolution = bool(p['targetsResolution'])
        self.cluster_gate = math.sin(math.radians(p['gateWidth']/2))
        chosen = dict(DIFFICULTY_SETTINGS['simulator'])
        settings = dict(settings or {})
        difficulty = settings.pop('difficulty', None)
        if difficulty is not None:
            if difficulty == 'arcade':
                raise NotImplementedError('Arcade single-unit IR track mode (seekerMultUnitTrack off) is not reconstructed')
            if difficulty not in DIFFICULTY_SETTINGS:
                raise ValueError('IR difficulty must be realistic or simulator')
            chosen.update(DIFFICULTY_SETTINGS[difficulty])
        for key, value in settings.items():
            if key not in chosen or not isinstance(value, bool):
                raise ValueError('Unknown or non-boolean IR seeker setting: '+str(key))
            chosen[key] = value
        self.settings = chosen
        self.track_rate = (math.radians(p['rateMax']) if chosen['limit_track_rate']
                           else UNLIMITED_TRACK_RATE_RADS)
        sun = _sun_constants(sun_constants)
        self.sun_mult = float(sun['sunInfraRedBrightnessMult'])
        self.sun_mask = int(sun['sunInfraRedBrightnessSourcesMask'])
        if self.sun_mult < 0 or not 0 <= self.sun_mask < 1 << 10:
            raise ValueError('Invalid IR sun constants')
        sun_bands = [k for k in range(10) if self.sun_mask >> k & 1]
        self.sun_band = sun_bands[0] if sun_bands else None
        # Loader 143FEC8B0/143FECD95..143FECE23: the falloff outside the FOV
        # reaches the 0.1 inclusion signal exactly at minAngleToSun.
        self.sun_weight = max([self.raw_weights[k] for k in sun_bands], default=0.)
        angle = math.radians(p['minAngleToSun'])
        s2 = math.sin(angle)**2
        x_min = min([C0]+[C0/self.raw_weights[k] for k in sun_bands])
        scale = self.sun_mult*C0
        ratio = .1*x_min/scale if scale > 0 else 0.
        self.sun_k = max(0., -math.log(max(ratio, 1e-6)))/s2 if s2 > 0 else 0.
        self.n = None
        self.w = (0., 0., 0.)
        self.boresight = None
        self.last_time = None
        self.last_seen = None
        self.rejection_age = 0.
        self.has_tracked = False
        self.last_measurement = None

    def update(self, time_s, dt_s, missile, scene):
        if not math.isfinite(time_s) or not math.isfinite(dt_s) or dt_s < 0:
            raise ValueError('IR time must be finite and dt nonnegative')
        if self.last_time is not None and time_s < self.last_time:
            raise ValueError('IR observation time must not decrease')
        if self.last_time == time_s:
            return self.last_measurement
        step = dt_s if self.last_time is None else time_s-self.last_time
        self.last_time = time_s
        p = self.p
        forward = _unit(_rotate(missile.orientation, (1., 0., 0.)))
        if self.boresight is None:
            self.boresight = forward
        predicted = None if self.n is None else _unit(_add(self.n, _scale(_cross(self.n, self.w), step)))
        desired = forward if predicted is None else predicted
        self.boresight = _slew(self.boresight, desired, self.track_rate*step)
        mechanical = math.radians(p['angleMax'])
        if _angle(forward, self.boresight) > mechanical:
            self.boresight = _slew(forward, self.boresight, mechanical)
        # Rectangular gate projections use a world basis, with missile up as
        # reference (and its right axis at the pole).
        reference = _rotate(missile.orientation, (0., 1., 0.))
        right = _cross(self.boresight, reference)
        if _dot(right, right) < 1e-20:
            right = _rotate(missile.orientation, (0., 0., 1.))
        right = _unit(right)
        up = _unit(_cross(right, self.boresight))
        sources = [(scene.target.identity, scene.target.position, scene.target_ir,
                    scene.target.present, getattr(scene, 'target_ir_extent_m', 0.))]
        sources.extend((f.identity, f.position, f.emission, f.present,
                        getattr(f, 'ir_extent_m', 0.)) for f in scene.flares)
        # Sample: (identity, n, signal, rejected, band, range_m, extent_m).
        gate_samples, outside_samples, visible = [], [], []
        # Contributor list rows: [identity, gate signal, outside signal].
        contributors = []
        clusters = []
        gimbal = mechanical if self.n is not None else math.radians(p['lockAngleMax'])
        for identity, position, emission, present, extent in sources:
            if not present:
                continue
            if any(not isinstance(k, int) or not 0 <= k <= 9 or
                   not math.isfinite(v) or v < 0 for k, v in emission.items()):
                raise ValueError('IR emission requires finite nonnegative normalized bands 0..9')
            if not math.isfinite(extent) or extent < 0:
                raise ValueError('IR source extent must be finite and nonnegative')
            r = _sub(position, missile.position)
            r2 = _dot(r, r)
            if r2 <= 0 or r2 > p['rangeMax']**2:
                continue
            distance = math.sqrt(r2)
            n = _scale(r, 1/distance)
            if (_angle(n, forward) > gimbal+1e-12 or
                    _angle(n, self.boresight) > self.half+1e-12):
                continue
            signal, band = max(((v*self.band_weights[k]/r2, k)
                                for k, v in emission.items() if k in self.band_weights),
                               default=(0., 0), key=lambda x: (x[0], -x[1]))
            if signal <= 0:
                continue
            visible.append(identity)
            rejected = bool((1 << band) & self.mask)
            u, v = _dot(n, up), _dot(n, right)
            inside = abs(u) < self.gate and abs(v) < self.gate
            weight = 1. if inside else p['outGateTransparency']
            gate_samples.append((identity, n, signal*weight, rejected, band, distance, extent))
            sample = (identity, n, signal, rejected, band, distance, extent)
            if inside:
                if len(contributors) < CONTRIBUTOR_LIMIT:
                    contributors.append([identity, signal*weight, 0.])
            elif self.resolution:
                # 143FEEC6A..143FEECE0: join the first cluster holding a member
                # whose edge gap is below sin(gateWidth/2) on both gate axes.
                size = extent/distance
                for cluster in clusters:
                    if any(abs(mu-u)+CLUSTER_SIZE_FACTOR*(ms+size) < self.cluster_gate and
                           abs(mv-v)+CLUSTER_SIZE_FACTOR*(ms+size) < self.cluster_gate
                           for mu, mv, ms in cluster['members']):
                        break
                else:
                    cluster = {'members': [], 'samples': []}
                    clusters.append(cluster)
                cluster['members'].append((u, v, size))
                cluster['samples'].append(sample)
            else:
                outside_samples.append(sample)
                if len(contributors) < CONTRIBUTOR_LIMIT:
                    contributors.append([identity, 0., signal])
        chosen_cluster = None
        if self.resolution and clusters:
            # 143FEFACE: the cluster whose mean direction projects nearest the
            # predicted line of sight becomes the outside set.
            best = NEAREST_CLUSTER_START
            for cluster in clusters:
                total_s = sum(x[2] for x in cluster['samples'])
                inverse = 1/total_s if abs(total_s) > 4e-19 else 0.
                mean = tuple(sum(x[2]*x[1][i] for x in cluster['samples'])*inverse for i in range(3))
                d2 = _dot(mean, up)**2+_dot(mean, right)**2
                if d2 < best:
                    best, chosen_cluster = d2, cluster
            if chosen_cluster is not None:
                outside_samples = list(chosen_cluster['samples'])
                room = CONTRIBUTOR_LIMIT-len(contributors)
                contributors.extend([x[0], 0., x[2]] for x in outside_samples[:max(0, room)])
        sun_signal, sun_in_gate, sun_direction = self._sun(scene)
        if sun_signal > SUN_INCLUSION_SIGNAL:
            # 143FEFD18 then 143FF0600..: in-gate weight 1, otherwise the gate
            # transparency; an out-of-gate sun also joins the outside set.
            u, v = _dot(sun_direction, up), _dot(sun_direction, right)
            sun_in_gate = abs(u) < self.gate and abs(v) < self.gate
            weight = 1. if sun_in_gate else p['outGateTransparency']
            rejected_sun = bool(self.mask & self.sun_mask)
            band = self.sun_band if self.sun_band is not None else 0
            gate_samples.append(('sun', sun_direction, sun_signal*weight, rejected_sun, band,
                                 SUN_PSEUDO_RANGE_M, SUN_PSEUDO_SIZE_M))
            if not sun_in_gate:
                outside_samples.append(('sun', sun_direction, sun_signal, rejected_sun, band,
                                        SUN_PSEUDO_RANGE_M, SUN_PSEUDO_SIZE_M))
        gate_total = sum(x[2] for x in gate_samples)
        chosen = gate_samples if gate_total > 1. else outside_samples
        selected_set = 'gate' if gate_total > 1. else 'outside'
        total = sum(x[2] for x in chosen)
        rejected = sum(x[2] for x in chosen if x[3])
        if rejected > p['signalRelRejectedTreshold']*total:
            self.rejection_age += step
        else:
            self.rejection_age = 0.
        suspended = self.rejection_age > p['rejectionReactionTime']
        accepted = total > 1. and not suspended
        reason = 'irccm_rejection' if suspended else 'no_signal' if not accepted else ''
        # The observation function writes the contributor list once it
        # accepts the measurement, before the observer's angular gate.
        observed = accepted
        measured = None
        if accepted:
            measured = _unit(tuple(sum(x[2]*x[1][i] for x in chosen) for i in range(3)))
            # Reacquisition resets only after the configured observer reset
            # age; missing input never supplies a geometric truth reset.
            reset = (self.n is None or self.last_seen is None or
                     time_s-self.last_seen > p['trackResetTimeMax'])
            if reset:
                self.n, self.w = measured, (0., 0., 0.)
            elif step > 0:
                residual = _cross(measured, predicted)
                if any(abs(x) > math.radians(p['angleGateRate'])*step for x in residual):
                    accepted, reason = False, 'angular_gate'
                else:
                    limit = self.track_rate*step
                    correction = tuple(_clip(x, -limit, limit) for x in residual)
                    self.n = _unit(_add(predicted, _scale(_cross(predicted, correction), p['filterAlpha'])))
                    self.w = tuple(_clip(w+p['filterBetta']*e/step, -10., 10.)
                                   for w, e in zip(self.w, correction))
            if accepted:
                self.last_seen = time_s
                self.has_tracked = True
                # Native min(max(extent/(2r_eff), sin(gateWidth/2)), sin(fov/2)),
                # extent and r_eff signal-weighted over the selected set. Point
                # sources (extent 0) reduce to the lower clamp.
                r_eff = sum(x[2]*x[5] for x in chosen)/total
                extent = sum(x[2]*x[6] for x in chosen)/total
                size_term = extent/(2*r_eff) if r_eff > 0 else 0.
                self.gate = min(max(size_term, math.sin(math.radians(p['gateWidth']/2))),
                                math.sin(self.half))
        if not accepted and predicted is not None:
            self.n = predicted
        age = None if self.last_seen is None else time_s-self.last_seen
        held = not accepted and age is not None and age <= p['prolongationTimeMax']
        valid = accepted or held
        mode = 'track' if accepted else 'suspended' if held and suspended else 'hold' if held else 'lost' if self.has_tracked else 'search'
        output_n = self.n if self.n is not None else self.boresight
        output_w = self.w
        if not valid and self.has_tracked:
            # Search reinitialization restores the full gate after the hold
            # expires. Failure while holding preserves the previous gate.
            self.n, self.w = None, (0., 0., 0.)
            self.boresight = forward
            self.gate = math.sin(self.half)
        # 143FF1DD3: identities with their share of the selected-set signal,
        # written only for an accepted measurement. The sun is not listed.
        column = 1 if selected_set == 'gate' else 2
        shares = (tuple((row[0], row[column]/total) for row in contributors)
                  if observed and total > 0 else ())
        result = SensorMeasurement(output_n, output_w, valid, mode,
            'ir_angular_observer' if accepted else 'ir_angular_prediction' if held else 'ir_no_solution',
            fresh=accepted, held=held,
            metadata={'signal': total, 'rejected_signal': rejected,
                      'rejection_age_s': self.rejection_age, 'selected_set': selected_set,
                      'gate_signal': gate_total, 'outside_signal': sum(x[2] for x in outside_samples),
                      'visible_identities': tuple(visible),
                      'selected_bands': {x[0]: x[4] for x in chosen if x[2] > 0},
                      'measured_direction': measured, 'reason': reason,
                      'gate_sine': self.gate, 'observation_age_s': age,
                      'contributors': shares,
                      'clusters': len(clusters), 'chosen_cluster_size':
                          len(chosen_cluster['samples']) if chosen_cluster else 0,
                      'sun_signal': sun_signal, 'sun_in_gate': sun_in_gate,
                      'track_rate_limit_rads': self.track_rate,
                      'settings': dict(self.settings),
                      'propagation': 'point_source_inverse_square_hard_fov',
                      'unsupported': ('finite_size_edge_response', 'sun_occlusion_ray_test_scene_supplied',
                                      'sky_background', 'sector_scan_designation',
                                      'arcade_single_unit_track')})
        self.last_measurement = result
        return result

    def _sun(self, scene):
        """Sun signal before inclusion: 143FF0AC3..143FF0D69.

        ``scene.sun_direction`` is a world unit vector toward the sun (Y up);
        ``scene.sun_visible`` replaces the native world ray test. The signal
        does not depend on range: sunMult * max(1,R_k^2) over the sun bands,
        full inside fov/2 + 0.5 deg, otherwise exp(-k sin^2(theta-0.5 deg)).
        """
        sun = getattr(scene, 'sun_direction', None)
        if sun is None or self.sun_weight <= 0 or self.sun_mult <= 0:
            return 0., False, None
        sun = _unit(tuple(float(x) for x in sun))
        if sun[1] <= 0:
            return 0., False, sun  # below the horizon
        cosine = _dot(sun, self.boresight)
        if cosine <= 0:
            return 0., False, sun
        sine = math.sqrt(max(0., 1-cosine*cosine))
        shifted = min(cosine*SUN_DISC_COS+sine*SUN_DISC_SIN, 1.)
        shifted2 = shifted*shifted
        edge = math.cos(self.half)
        if shifted2 > abs(edge)*edge:
            falloff = 1.
        else:
            falloff = max(math.exp(SUN_FOV_SHARPNESS*(shifted2-1.)),
                          math.exp(self.sun_k*(shifted2-1.)))
        signal = self.sun_weight*self.sun_mult*falloff
        if signal <= SUN_OCCLUSION_TEST_SIGNAL or not getattr(scene, 'sun_visible', True):
            return 0., False, sun
        return signal, False, sun
