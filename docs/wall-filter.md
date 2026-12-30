# Wall filter

The network can report a wall or a door frame as a person. If `AcquireTarget` has a
`static_map`, the server drops a person if fewer than 10% of the scan points within 350 mm of
it are more than 200 mm from a map point. A point counts only for the nearest person, so a leg near a real
person does not keep a false person on the wall beside them. The false person can still stay
if a leg is nearer to it, as in a long step, or if the detector misses the real person in
that scan. The map must be the one that the laser poses refer to. It is for that call only.
The server writes to the log of each call if the filter is on. Without a map nothing is dropped.

The filter also joins two detections of one person, because the second one would end the target
with `AMBIGUOUS`. Two detections become one person between the legs if each has only one leg of
its own, at most 200 mm wide, and both legs together are at most 450 mm wide. Points on the map
do not count as legs. Two persons this close together who each show only one leg also become one.
This did not happen in 1200 simulator scans of two computed persons with their centres 500 to
800 mm apart. The two widths are not measured on real persons. Without a map no detections are
joined.

**Warning:** the filter can also drop a real person near a wall. If that is a second person close
to the target, the session does not end with `AMBIGUOUS`. NuuOps uses the filter with the real
robot, but it is not tested with recordings of real people near walls. That test is still
necessary.

In a test
with simulator scans and a computed two-leg person, the filter kept 82% of the detections at
120 to 200 mm from a wall, 92% at 200 to 300 mm and all from 300 mm. With two computed
persons 500 to 650 mm apart at 150 to 400 mm from a wall, it kept 103 of 113 detections (96
scans at 4 places). A person at 150 to 200 mm can be dropped beside another person or beside a
false person, because the other one takes some of the points. A pose error of more than
about 100 mm lets false persons through again.
