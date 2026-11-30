"""Full BAM model of the arm's Feetech STS3215 12 V servos, for CPU MuJoCo.

huarm/arm_v2.xml carries a linearised version of this model (a PD position
servo plus joint damping/frictionloss, see gen_arm_v2.py) because MJX can't run
BAM. This module loads the same XML, turns joint1..5 into torque motors and
drives them with bam.mujoco.MujocoController, which adds the m6 friction
(load-dependent, Stribeck) and the firmware's target rate limit on top:

    m, d, ctrl = load_bam_arm("huarm/arm_v2.xml")
    while running:
        for n, q in zip(ARM_ACTUATORS, q_targets):
            ctrl.set_q_target(n, q)
        ctrl.update()          # once per mj_step
        mujoco.mj_step(m, d)

Needs `pip install better-actuator-models`. The parameters are the identified
feetech_sts3215_12V/m6.json from Rhoban/bam PR #20, which isn't in a bam release
yet. bam 1.0.1 ignores its command_delay term.
"""
import json
import os

import mujoco
import numpy as np
from bam.model import load_model_from_dict
from bam.mujoco import MujocoController

PARAMS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      'actuators', 'feetech_sts3215_12V_m6.json')
ARM_ACTUATORS = ['joint1', 'joint2', 'joint5', 'joint3', 'joint4']


def load_sts3215_12v(kp=32, vin=12.0):
    """bam Model of the 12 V STS3215. kp is the P register written to the servos."""
    with open(PARAMS) as f:
        data = json.load(f)
    # PR #20 registers this as "sts3215_12v": the same STS3215Actuator with vin=12.
    data['actuator'] = 'sts3215'
    model = load_model_from_dict(data)
    model.actuator.vin = vin
    model.actuator.kp = kp
    return model


STALL_NM = 2.94   # datasheet stall torque, the same cap as arm_v2.xml's forcerange


def load_bam_arm(xml_path, kp=32, names=ARM_ACTUATORS, stall_nm=STALL_NM):
    """Compile xml_path with `names` as raw torque motors and return
    (mj_model, mj_data, controller), with the controller reset to qpos0.
    stall_nm caps the motor torque (bam's max_current clip); None leaves only
    bam's duty-cycle limit (~6.3 N*m for the fitted 12 V parameters)."""
    spec = mujoco.MjSpec.from_file(xml_path)
    for a in spec.actuators:
        if a.name in names:
            a.dyntype = mujoco.mjtDyn.mjDYN_NONE
            a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            a.gainprm[:] = 0
            a.gainprm[0] = 1
            a.biastype = mujoco.mjtBias.mjBIAS_NONE
            a.biasprm[:] = 0
            a.ctrllimited = False   # BAM limits the torque through the duty cycle
            a.forcelimited = False
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    model = load_sts3215_12v(kp)
    max_current = None if stall_nm is None else stall_nm / model.kt.value
    ctrl = MujocoController(model, names, m, d, max_current=max_current)
    reset(ctrl, d)
    return m, d, ctrl


def reset(ctrl, d):
    """Hold the current pose. Call after mj_resetData or setting qpos."""
    ctrl.reset(d.qpos)
    # bam 1.0.1's STS3215 only initialises its rate-limited target in load_log().
    ctrl.model.actuator.q_target_smooth = np.array(ctrl.q_target, dtype=float)
    ctrl.last_ts = d.time
