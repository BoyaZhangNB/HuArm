//
//  ARPositionManager.swift
//  Teleop
//
//  Tracks the iPhone's position in 3D space using ARKit's visual-inertial
//  odometry (world tracking). This is the standard way to get a metric x/y/z
//  position from an iPhone -- CoreMotion alone only gives acceleration /
//  orientation, not position.
//
//  ARKit's camera transform reports position in meters, in a world frame
//  fixed at the point tracking started. `resetOffset()` re-zeros that frame
//  to the phone's current location, so the app can be "re-homed" whenever
//  the operator wants (x,y,z) == (0,0,0) at the current pose.
//
//  The world frame is gravity-aligned (+y up), so the phone's tilt never
//  enters (x, y, z). Its heading (yaw about +y) is fixed by ARKit at session
//  start, though, so `resetOffset()` also snapshots the phone's current
//  heading into `heading`. A receiver that rotates (x, z) by -heading gets
//  displacements in a frame whose -z is "where the phone's top edge pointed
//  at reset" -- see `headingOf`.
//

import ARKit
import Combine

@MainActor
final class ARPositionManager: NSObject, ObservableObject {
    @Published private(set) var rawPosition = SIMD3<Double>(repeating: 0)
    @Published private(set) var offsetPosition = SIMD3<Double>(repeating: 0)
    /// Phone yaw (rad, about world +y) at the last reset; 0 until the first.
    /// R_y(heading) * (0, 0, -1) is the horizontal direction the phone's top
    /// edge pointed at that moment.
    @Published private(set) var heading: Double = 0
    private var rawHeading: Double = 0
    @Published private(set) var trackingStateDescription = "Not started"
    @Published private(set) var isRunning = false

    private let session = ARSession()
    private var offset = SIMD3<Double>(repeating: 0)
    /// Set by `start()`: the next AR frame re-zeroes (x, y, z) and heading.
    /// `.resetTracking` puts the world origin and yaw wherever the phone is
    /// when the session (re)starts, so an offset/heading kept from a previous
    /// session would make the first streamed position jump.
    private var zeroOnNextFrame = false

    override init() {
        super.init()
        session.delegate = self
    }

    var isSupported: Bool {
        ARWorldTrackingConfiguration.isSupported
    }

    func start() {
        guard isSupported else {
            trackingStateDescription = "ARKit not supported on this device"
            return
        }
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = []
        offset = .zero
        offsetPosition = .zero
        zeroOnNextFrame = true
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        isRunning = true
    }

    func stop() {
        session.pause()
        isRunning = false
        trackingStateDescription = "Stopped"
    }

    /// Re-zeroes (x, y, z) to the phone's current position.
    func resetOffset() {
        offset = rawPosition
        offsetPosition = .zero
        heading = rawHeading
    }

    /// Yaw of the phone about world +y, ignoring pitch/roll. Uses the
    /// direction of the phone's top edge (ARKit camera -x in portrait),
    /// projected onto the horizontal plane -- well defined when the phone is
    /// held flat. When the phone is upright the top edge points up and its
    /// projection vanishes, so the back camera's view direction (-z) is used
    /// instead.
    nonisolated static func headingOf(_ m: simd_float4x4) -> Double {
        let top = -SIMD3<Double>(Double(m.columns.0.x), Double(m.columns.0.y), Double(m.columns.0.z))
        let look = -SIMD3<Double>(Double(m.columns.2.x), Double(m.columns.2.y), Double(m.columns.2.z))
        let f = (top.x * top.x + top.z * top.z) > 0.25 ? top : look
        // R_y(psi) * (0, 0, -1) = (-sin psi, 0, -cos psi) = f (normalized)
        return atan2(-f.x, -f.z)
    }
}

extension ARPositionManager: ARSessionDelegate {
    nonisolated func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let t = frame.camera.transform.columns.3
        let raw = SIMD3<Double>(Double(t.x), Double(t.y), Double(t.z))
        let yaw = ARPositionManager.headingOf(frame.camera.transform)
        let tracking = frame.camera.trackingState

        Task { @MainActor in
            self.rawPosition = raw
            self.rawHeading = yaw
            if self.zeroOnNextFrame {
                self.zeroOnNextFrame = false
                self.resetOffset()
                return
            }
            self.offsetPosition = raw - self.offset
            switch tracking {
            case .normal:
                self.trackingStateDescription = "Normal"
            case .notAvailable:
                self.trackingStateDescription = "Not available"
            case .limited(.excessiveMotion):
                self.trackingStateDescription = "Limited (moving too fast)"
            case .limited(.insufficientFeatures):
                self.trackingStateDescription = "Limited (low detail / low light)"
            case .limited(.initializing):
                self.trackingStateDescription = "Initializing…"
            case .limited(.relocalizing):
                self.trackingStateDescription = "Relocalizing…"
            case .limited:
                self.trackingStateDescription = "Limited"
            }
        }
    }

    nonisolated func session(_ session: ARSession, didFailWithError error: Error) {
        Task { @MainActor in
            self.trackingStateDescription = "Error: \(error.localizedDescription)"
            self.isRunning = false
        }
    }
}
