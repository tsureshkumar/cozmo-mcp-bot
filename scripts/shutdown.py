import time
import pycozmo

cli = pycozmo.Client()
cli.start()
cli.connect()
cli.wait_for_robot()

print("Connected to Cozmo. Sending ShutdownRobot packet...")

pkt = pycozmo.protocol_encoder.ShutdownRobot()
cli.conn.send(pkt)

time.sleep(1)
cli.disconnect()
cli.stop()
print("Done.")
