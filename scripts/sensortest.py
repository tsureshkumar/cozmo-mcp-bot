import time
import pycozmo


def on_robot_state(cli: pycozmo.Client, pkt: pycozmo.protocol_encoder.RobotState):
    """Callback triggered ~30 times per second with live sensor telemetry."""
    on_robot_state.counter += 1
    if on_robot_state.counter % 30 != 1:
        return

    flags = pkt.status
    is_on_charger = bool(flags & 0x1000)
    is_charging = bool(flags & 0x2000)
    is_picked_up = bool(flags & 0x08)
    cliff_detected = bool(flags & 0x4000)

    batt_v = pkt.battery_voltage
    batt_pct = max(0, min(100, int(((batt_v - 3.50) / (4.20 - 3.50)) * 100)))

    print("-" * 55)
    print(f"Battery Voltage : {batt_v:.3f} V (~{batt_pct}%)")
    print(f"Power State     : On Charger={is_on_charger} | Charging={is_charging}")
    print(f"Physical State  : Picked Up={is_picked_up} | Cliff={cliff_detected} | Raw Flags=0x{flags:04x}")
    print(f"Head / Lift     : Head={pkt.head_angle_rad:.2f} rad | Lift={pkt.lift_height_mm:.1f} mm")
    print(f"Wheels (mm/s)   : Left={pkt.lwheel_speed_mmps:.1f} | Right={pkt.rwheel_speed_mmps:.1f}")
    print(f"Cliff Sensors   : {list(pkt.cliff_data_raw)}")
    print(f"Accelerometer   : X={pkt.accel_x:.1f}, Y={pkt.accel_y:.1f}, Z={pkt.accel_z:.1f}")
    print(f"Gyroscope       : X={pkt.gyro_x:.2f}, Y={pkt.gyro_y:.2f}, Z={pkt.gyro_z:.2f}")


on_robot_state.counter = 0


def main():
    with pycozmo.connect() as cli:
        print("Connected! Reading telemetry for 10 seconds...")
        cli.add_handler(pycozmo.protocol_encoder.RobotState, on_robot_state)
        time.sleep(10)


if __name__ == "__main__":
    main()
