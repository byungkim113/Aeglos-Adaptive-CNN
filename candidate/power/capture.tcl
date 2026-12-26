# Exclude reset and MMCM lock. Include threshold setup, SPI input and result polling.
run 300 us
set objects [get_objects -r /tb_activity/dut/*]
if {[llength $objects] == 0} {error "No activity signals under tb_activity/dut"}
open_saif switching.saif
log_saif $objects
run all
close_saif
quit
