
from isaacgym import gymapi


gym = gymapi.acquire_gym()

for x in dir(gymapi):
    print("gymapi",x)

for x in dir(gym):
    print("gym",x)

print(gym.create_actor.__doc__)