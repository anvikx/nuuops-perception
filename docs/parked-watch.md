# Parked watch

`AcquireTarget` with `watch` starts a watch: the server searches while the robot is parked, with
no limit to lock. Without `watch`, a call must lock in 30 seconds as before.

* Each `ACQUIRING` reply has a `search_state`: the server learns, or sees nobody, one person who is
  not stable yet, or several persons.
* A candidate can be locked only after `RequestConfirmation`, and only for 10 seconds. The end of
  that time, or `WithdrawConfirmation`, does not end the watch.
* The limit of 600 seconds for a call counts from the lock.
* Before the lock, a slow detection does not end the watch. If a scan is older than
  `stale_timeout_ns` when its answer is ready, or the scans have a gap of that length, the
  server drops the candidate and searches on. It keeps the learned surroundings. A dropped
  candidate cannot be locked.
* Before the lock, the watch ends with `STALE` if the server waits `stale_timeout_ns` for a new
  scan, or if the core has no answer after 1.5 seconds. From the lock on, the age of the scan
  counts as in each call.
* The server keeps the last learned surroundings of each robot in memory, for 16 robots at
  most. The next watch uses them if `parked_place_id` is the same and the laser moved at most
  50 mm and turned at most 0.5 degrees. Otherwise it learns again. A restart of the server
  clears them.
* A larger move before the lock drops the candidate, and the watch learns again.
* The server also keeps, for 16 robots at most, the last measured position of the person whom a
  watch locked. The next watches of this robot do not learn or hide the scan points within 400 mm
  of it, so a person who stands still after a loss is found again. This holds at each place of
  the robot, because the robot usually stops at a new place after a loss. The next lock of a
  watch replaces the position, and a restart of the server clears it.

The two movement limits are estimates and are not measured on the LD-90. The server does not see
a change of the surroundings at the same place: an object that was moved after the learning can
be seen as a person, until the client sends a new `parked_place_id`.

An object within 400 mm of the kept position that looks like a person can be proposed after the
person left. A client that confirms without the operator can then follow this object. Check this
again before the use on the real LD-90. The object also counts as a person in the zone, so the
watch can see several persons and propose nobody.

Surroundings that were learned with a kept position do not include the objects near it. These
objects stay visible at that place after the next lock, until the server learns the surroundings
again.

A person who moved more than 400 mm from the kept position and then stands still during the
learning is still hidden. The 400 mm come from simulated scans: the leg points of a still person
were up to 264 mm from the kept position, and the rest is for a small move.
