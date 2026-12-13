"""Generate huarm/arm_v3.xml: arm_v2 with the bow on a series spring behind the frog servo.

arm_v2 bolts the whole bow to the frog servo's output: everything below
`bow_frog` turns rigidly with the torque-driven `bow_frog_hinge`. In v3 the
servo turns only the clamp (bow_clamp/bow_jaw). The bow itself (frog_geom and
the bow_link_0 subtree) hangs off the clamp on three rotational springs
through the frog hinge point, one per bow_frog axis (see SPRINGS):
`bow_spring_hinge` about the frog hinge axis itself (world vertical: the bow
swings sideways, into and out of the string), `bow_spring_pitch` about
bow_frog x (the bow's middle swings up and down) and `bow_spring_roll` about
bow_frog z (the bow twists about its own length). Every rest angle is 0, i.e.
the bow lines up with the clamp, so with no load and in steady state the bow
sits where v2's would, up to a sag of tau_gravity / k under its own weight.

The file is a text patch of arm_v2.xml, as gen_arm_v2.py patches arm.xml, so
v3 picks up any regeneration of v2. Run gen_arm_v2.py first if v2 changed.
"""
import json
import math
import os

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))

SPRING_NM_PER_RAD = 1.0 / math.radians(5.0)   # ~1 N*m per 5 deg
SPRING_ZETA = 2.5                              # overdamped: no ringing, the bow creeps back
SPRING_RANGE_DEG = 10.0                        # hard stop, +-10 deg
SWING_MID_M = 0.015                            # pitch hard stop: +-1.5 cm at the middle of the hair
# name -> (axis in the bow_frog frame, stiffness N*m/rad, hard stop rad or None
# for "from SWING_MID_M"). Each joint's damping is SPRING_ZETA at the bow's
# inertia about that axis, computed from the compiled model.
SPRINGS = {
    'bow_spring_hinge': ('0 1 0', SPRING_NM_PER_RAD, math.radians(SPRING_RANGE_DEG)),  # sideways (frog axis)
    'bow_spring_pitch': ('1 0 0', SPRING_NM_PER_RAD, None),                           # up / down
    'bow_spring_roll':  ('0 0 1', SPRING_NM_PER_RAD, math.radians(SPRING_RANGE_DEG)), # twist about the bow
}
# ---- frog servo: an STS3215 12 V in position mode, like the arm servos ----
# arm_v2 drives bow_frog_hinge with an ideal torque <motor>. The hardware's
# servo 3 is a normal STS3215 at firmware P = FROG_KP, made to push with a
# torque by placing its goal ahead of its present angle
# (hardware/sts_servo.py ServoTorque). ErhuEnv does that conversion every
# physics substep when the frog actuator is a position servo (see
# ErhuEnv.pipeline_step). Same BAM m6 servo model
# as gen_arm_v2.py's arm servos, so envs/utils_bam.py also runs its delay, rate
# limit, duty clip and friction on the frog. Its rotor/gearbox armature also
# keeps the light clamp from forming a ~180 Hz mode against the bow spring.
FROG_KP = 4                     # firmware P register on servo 3
BAM = json.load(open(f'{ROOT}/actuators/feetech_sts3215_12V_m6.json'))
SERVO_VIN, BAM_ERROR_GAIN, SERVO_STALL_NM = 12.0, 0.166, 2.94   # as gen_arm_v2.py
FROG_KP_NM = BAM_ERROR_GAIN * BAM['error_gain_ratio'] * FROG_KP * SERVO_VIN * BAM['kt'] / BAM['R']
SERVO_KV = BAM['kt'] ** 2 / BAM['R']   # back-EMF, independent of P
FROG_RANGE = 2.0944                    # 120 deg: the hinge range and goal range, = the hardware's --frog-range

src = open(f'{ROOT}/arm_v2.xml').read()
FROG_JOINT = ('<joint name="bow_frog_hinge"\n' + ' ' * 44 + 'type="hinge"\n' + ' ' * 44 +
              'axis="0 1 0"\n' + ' ' * 44 + 'damping="0.05"\n')
assert src.count(FROG_JOINT) == 1, 'bow_frog_hinge in arm_v2.xml no longer looks as expected'
src = src.replace(FROG_JOINT, FROG_JOINT.replace(
    'damping="0.05"\n',
    f'damping="{BAM["friction_viscous"]:.4g}"\n' + ' ' * 44 +
    f'frictionloss="{BAM["friction_base"]:.4g}"\n' + ' ' * 44 + f'armature="{BAM["armature"]:.4g}"\n'))
# v3's frog hinge (clamp only, the bow rides on springs) can swing +-120 deg,
# past arm_v2's +-90.
FROG_LIMIT = 'limited="true"\n' + ' ' * 44 + 'range="-1.57 1.57"/>'
frog_at = src.index('<joint name="bow_frog_hinge"')
assert src.index(FROG_LIMIT, frog_at) < src.index('/>', frog_at) + 2, 'bow_frog_hinge range in arm_v2.xml no longer looks as expected'
src = (src[:frog_at] + src[frog_at:].replace(
    FROG_LIMIT, f'limited="true"\n' + ' ' * 44 + f'range="-{FROG_RANGE} {FROG_RANGE}"/>', 1))

FROG_MOTOR = src[src.index('        <!-- Direct torque motor on bow_frog_hinge'):
                 src.index('    </actuator>')]
assert 'ctrlrange="-1 1"/>' in FROG_MOTOR, 'bow_frog_motor in arm_v2.xml no longer looks as expected'
src = src.replace(FROG_MOTOR, f'''        <!-- arm_v3: bow_frog_hinge is an STS3215 12 V position servo like the
             arm's, at firmware P = {FROG_KP}: kp = {FROG_KP_NM:.4g} N*m/rad, kv = back-EMF
             {SERVO_KV:.4g} N*m*s, forcerange = stall. ctrl is a goal angle (rad). The
             policy still commands a torque: ErhuEnv turns it into the goal
             q + clip(tau / kp, +-frog_max_err) every physics substep, the
             conversion hardware/sts_servo.py's ServoTorque does on servo 3,
             run at the sim rate. Declared last
             so it is ctrl[-1] / action[-1]. -->
        <general name="bow_frog_hinge" joint="bow_frog_hinge" ctrllimited="true" ctrlrange="-{FROG_RANGE} {FROG_RANGE}" forcerange="-{SERVO_STALL_NM} {SERVO_STALL_NM}"
                 dyntype="filter" dynprm="{BAM['command_delay']:.4g} 0 0"
                 gaintype="fixed" gainprm="{FROG_KP_NM:.4g} 0 0"
                 biastype="affine" biasprm="0 -{FROG_KP_NM:.4g} -{SERVO_KV:.4g}"/>
''')

# ---- wrap the bow (everything in bow_frog after the clamp meshes) in a sprung body ----
IND = ' ' * 40                     # indentation of bow_frog's children
start = src.index(IND + '<geom name="frog_geom"')
end = src.index('\n' + ' ' * 36 + '</body>', start)   # bow_frog's closing tag
bow = src[start:end].rstrip()
bow = '\n'.join(('    ' + ln) if ln.strip() else '' for ln in bow.split('\n'))


def build(damping, ranges):
    """`damping`, `ranges`: name -> value for every joint in SPRINGS."""
    joints = '\n'.join(
        f'{IND}    <joint name="{n}" type="hinge" axis="{ax}"\n'
        f'{IND}           stiffness="{k:.4g}" springref="0" damping="{damping[n]:.4g}"\n'
        f'{IND}           limited="true" range="{-ranges[n]:.4f} {ranges[n]:.4f}"/>'
        for n, (ax, k, _) in SPRINGS.items())
    body = (f'{IND}<!-- arm_v3: the bow rides on three rotational springs through the frog\n'
            f'{IND}     hinge point, {SPRING_NM_PER_RAD:.4g} N*m/rad (~1 N*m per 5 deg) each, rest\n'
            f'{IND}     angle 0 (aligned with the clamp), damping ratio {SPRING_ZETA} (overdamped):\n'
            f'{IND}     bow_spring_hinge about the frog hinge axis (sideways, +-{SPRING_RANGE_DEG:g} deg),\n'
            f'{IND}     bow_spring_pitch about x (the hair middle swings up/down, hard\n'
            f'{IND}     stop at +-{SWING_MID_M * 100:g} cm there) and bow_spring_roll about z (twist about\n'
            f'{IND}     the bow, +-{SPRING_RANGE_DEG:g} deg). No encoders: ErhuEnv observes none of them. -->\n'
            f'{IND}<body name="bow_body" pos="0 0 0">\n'
            f'{joints}\n\n'
            f'{bow}\n'
            f'{IND}</body>\n')
    xml = src[:start] + body + src[end:]
    xml = xml.replace('<mujoco model="erhu_arm_v2">', '<mujoco model="erhu_arm_v3">', 1)
    xml = xml.replace('    <compiler', f'''    <!-- arm_v3 = arm_v2 (generated from it by gen_arm_v3.py) except that the
         frog servo drives only the clamp, and the bow hangs off the clamp on
         three {SPRING_NM_PER_RAD:.4g} N*m/rad springs (sideways about the frog hinge axis,
         up/down, twist), so unloaded and at steady state the bow follows the
         servo like v2's. The frog is an STS3215 position servo at P = {FROG_KP}
         (v2: an ideal torque motor), with the arm servos' joint
         friction/armature; see the actuator comment. -->

    <compiler''', 1)
    return xml


def spring_geometry(xml):
    """Per spring joint, at qpos0: the bow's effective inertia about it
    (kg*m^2) and the middle of the hair's distance from its axis (m)."""
    m = mujoco.MjModel.from_xml_string(xml, {'erhu.xml': open(f'{ROOT}/erhu.xml', 'rb').read(),
                                             **{f'meshes/erhu_arm_v2/{f}': open(f'{ROOT}/meshes/erhu_arm_v2/{f}', 'rb').read()
                                                for f in os.listdir(f'{ROOT}/meshes/erhu_arm_v2')}})
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    mid = (d.site('bow_hair_frog_site').xpos + d.site('bow_hair_tip_site').xpos) / 2
    out = {}
    for n in SPRINGS:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        dof = m.jnt_dofadr[j]
        lever = float(np.linalg.norm(np.cross(d.xaxis[j], mid - d.xanchor[j])))
        out[n] = (float(M[dof, dof]), lever)
    return out


geo = spring_geometry(build({n: 0.0 for n in SPRINGS}, {n: 0.1 for n in SPRINGS}))
damping = {n: 2 * SPRING_ZETA * math.sqrt(k * geo[n][0]) for n, (_, k, _) in SPRINGS.items()}
ranges = {n: (r if r is not None else math.atan(SWING_MID_M / geo[n][1]))
          for n, (_, _, r) in SPRINGS.items()}
xml = build(damping, ranges)
open(f'{ROOT}/arm_v3.xml', 'w').write(xml)
print(f'written {len(xml)}; frog servo P = {FROG_KP}: kp = {FROG_KP_NM:.4g} N*m/rad')
for n, (_, k, _) in SPRINGS.items():
    I, lever = geo[n]
    print(f'  {n:17s} k = {k:.4g} N*m/rad, I = {I:.3g} kg*m^2, f_n = {math.sqrt(k / I) / (2 * math.pi):.3g} Hz, '
          f'damping = {damping[n]:.4g}, range +-{math.degrees(ranges[n]):.2f} deg '
          f'(+-{lever * math.tan(ranges[n]) * 100:.2f} cm at the hair middle)')
