# Power of the routed design with simulated switching activity (SAIF from sim/out/tb_pwr: 6 CIFAR images back to back,
# 125 MHz, deployed thresholds incl. retry) instead of Vivado's vectorless default.
# usage: vivado -mode batch -source vivado/power_saif.tcl -tclargs <post_route.dcp> <pwr.saif> <out.rpt>
lassign $argv dcp saif rpt
open_checkpoint $dcp
read_saif -strip_path tb_pwr $saif
report_power -file $rpt
report_power -hier all -file [string map {.rpt _hier.rpt} $rpt]
