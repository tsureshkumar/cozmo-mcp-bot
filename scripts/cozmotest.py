import time
import pycozmo

print("Attempting to connect to Cozmo...")
with pycozmo.connect() as cli:
    print("Connected successfully!")
    
    # Cozmo will raise his lift arm up and down
    print("Moving lift...")
    cli.set_lift_height(1.0) # 1.0 is max height
    time.sleep(1.5)
    cli.set_lift_height(0.0) # 0.0 is lowest height
    time.sleep(1.5)
    
    print("Test complete!")

