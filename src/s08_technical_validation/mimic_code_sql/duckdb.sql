-- dependencies
.print 'demographics/icustay_times.sql'
.read demographics/icustay_times.sql
.print 'demographics/icustay_hourly.sql'
.read demographics/icustay_hourly.sql
.print 'demographics/weight_durations.sql'
.read demographics/weight_durations.sql
.print 'measurement/urine_output.sql'
.read measurement/urine_output.sql

-- measurement
.print 'measurement/bg.sql'
.read measurement/bg.sql
.print 'measurement/chemistry.sql'
.read measurement/chemistry.sql
.print 'measurement/complete_blood_count.sql'
.read measurement/complete_blood_count.sql
.print 'measurement/enzyme.sql'
.read measurement/enzyme.sql
.print 'measurement/gcs.sql'
.read measurement/gcs.sql
.print 'measurement/oxygen_delivery.sql'
.read measurement/oxygen_delivery.sql
.print 'measurement/urine_output_rate.sql'
.read measurement/urine_output_rate.sql
.print 'measurement/ventilator_setting.sql'
.read measurement/ventilator_setting.sql
.print 'measurement/vitalsign.sql'
.read measurement/vitalsign.sql

-- medication
.print 'medication/antibiotic.sql'
.read medication/antibiotic.sql
.print 'medication/dobutamine.sql'
.read medication/dobutamine.sql
.print 'medication/dopamine.sql'
.read medication/dopamine.sql
.print 'medication/epinephrine.sql'
.read medication/epinephrine.sql
.print 'medication/norepinephrine.sql'
.read medication/norepinephrine.sql

-- treatment
.print 'treatment/ventilation.sql'
.read treatment/ventilation.sql

-- score
.print 'score/sofa.sql'
.read score/sofa.sql

-- sepsis
.print 'sepsis/suspicion_of_infection.sql'
.read sepsis/suspicion_of_infection.sql

-- final tables which were dependent on one or more prior tables
.print 'sepsis/sepsis3.sql'
.read sepsis/sepsis3.sql
