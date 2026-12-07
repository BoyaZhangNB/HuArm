//
//  DataPacket.swift
//  Teleop
//
//  Defines PositionPacket and ControlPacket, the two wire formats sent to
//  the robot (see below).
//
//  Wire formats sent to the robot. Position/torque is high-rate and
//  loss-tolerant, so it goes out over UDP as `PositionPacket`. reset/collect
//  are state changes that must arrive, so they go out over TCP as
//  `ControlPacket` (see TCPClient for the newline-delimited framing).
//  `CommandPacket` is the bow target the operator dials in on the Bow
//  Command page; like position it is streamed continuously and is
//  loss-tolerant (the robot holds the last value it received), so it also
//  goes out over UDP -- but to its own port, since it is consumed by
//  inference.py (a running policy) rather than teleop.py.
//
//  PositionPacket, one JSON object per UDP datagram:
//  {"x": <float>, "y": <float>, "z": <float>, "torque": <float>, "heading": <float>}
//
//  x/y/z is the phone's displacement since the last reset in the robot/sim
//  convention -- +x forward, +y left, +z up -- taken from ARKit's
//  gravity-aligned world frame, so phone tilt never changes it. heading is
//  the phone's yaw (rad, about up) captured at that same reset (see
//  ARPositionManager.headingOf). hardware/teleop.py rotates (x, y) about +z
//  by -heading so the axes follow the way the phone faced at reset; the sim
//  teleop.py ignores it.
//
//  ControlPacket, one JSON object per newline-terminated TCP send:
//  {"reset": <bool>, "collect": <bool>}
//
//  CommandPacket, one JSON object per UDP datagram:
//  {"velocity": <double>, "pressure": <double>}
//
//  velocity is the desired signed lateral bow speed in m/s (its sign is the
//  stroke direction along the erhu's own left/right axis) and pressure is
//  the desired bow-hair/A-string contact force in newtons. Both fields are
//  always sent: inference.py drops a datagram missing either rather than
//  half-applying it.
//
//  torque is a signed N*m value in [-FrogTorqueLimits.maxTorque,
//  +FrogTorqueLimits.maxTorque], set directly by the operator via the torque
//  slider, giving teleop.py's bow_frog_hinge motor its torque target (0 =
//  passive hinge -- see ErhuEnv's action[5] docstring). Unlike x/y/z it is
//  sent as an absolute value, not a delta from the last reset -- there is
//  no "origin" for a torque to be relative to.
//
//  On the receiving (Python) side, `json.loads(datagram)` turns this into a
//  dict with True/False for the booleans, matching the requested schema.
//

import Foundation

struct PositionPacket: Codable {
    let x: Double
    let y: Double
    let z: Double
    let torque: Double
    let heading: Double

    func encoded() -> Data? {
        try? JSONEncoder().encode(self)
    }
}

struct ControlPacket: Codable {
    let reset: Bool
    let collect: Bool

    func encoded() -> Data? {
        try? JSONEncoder().encode(self)
    }
}

struct CommandPacket: Codable {
    let velocity: Double
    let pressure: Double

    func encoded() -> Data? {
        try? JSONEncoder().encode(self)
    }
}

/// Defaults shared by both pages, so the robot's address and the port each
/// receiver listens on are stated once.
///
/// The three ports match the Python side's own defaults: teleop.py binds
/// 5005 (position, UDP) and 5006 (control, TCP); inference.py binds 5007
/// for bow commands (its --command-port).
enum RobotDefaults {
    static let host = "192.168.1.149"
    static let positionPort = "5005"
    static let controlPort = "5006"
    static let commandPort = "5007"
}

/// Limits of the bow-command sliders. These mirror ErhuEnv's traj_v_limit /
/// traj_p_max defaults -- the span of the scripted reference stroke the
/// policy was trained against. inference.py clips anything outside this
/// range back into it (unless run with --no-clip-command), so sending
/// further would not buy any extra bow speed or force, only an
/// off-distribution target the policy never saw.
enum BowCommandLimits {
    static let velocityLimit: Double = 0.1   // m/s, symmetric
    static let pressureMax: Double = 1.0     // N
}

/// Limit of the frog-torque slider. Mirrors the bow_frog_motor ctrlrange in
/// huarm/arm.xml (ErhuEnv.max_frog_torque); teleop.py clips anything beyond
/// it anyway.
enum FrogTorqueLimits {
    static let maxTorque: Double = 1.0       // N*m, symmetric
}
