## ZERO7 (XC7S25CSGA225-1) constraints for zero7_top. Pins come from ZERO7FPGA_Connection-table_261109_001.pdf.
## (The organiser's sample Zero7.xdc lists pin A19, which does not exist on CSGA225, and rp_gpio12 twice; don't copy those lines.)

## 20 MHz oscillator
set_property -dict { PACKAGE_PIN B13 IOSTANDARD LVCMOS33 } [get_ports clk]
create_clock -name sys_clk_pin -period 50.000 -waveform {0 25} [get_ports clk]

## Raspberry Pi SPI0 (all bank 15)
set_property -dict { PACKAGE_PIN A8  IOSTANDARD LVCMOS33 } [get_ports rp_gpio11]   ;# SPI0 SCLK (Pi pin 23)
set_property -dict { PACKAGE_PIN D9  IOSTANDARD LVCMOS33 } [get_ports rp_gpio8]    ;# SPI0 CE0  (Pi pin 24)
set_property -dict { PACKAGE_PIN A6  IOSTANDARD LVCMOS33 } [get_ports rp_gpio10]   ;# SPI0 MOSI (Pi pin 19)
set_property -dict { PACKAGE_PIN A7  IOSTANDARD LVCMOS33 } [get_ports rp_gpio9]    ;# SPI0 MISO (Pi pin 21)
set_property -dict { PACKAGE_PIN C9  IOSTANDARD LVCMOS33 } [get_ports rp_gpio25]   ;# result-ready toggle (Pi pin 22)

## On-board LEDs
set_property -dict { PACKAGE_PIN N1  IOSTANDARD LVCMOS33 } [get_ports led0]        ;# S7_LED0
set_property -dict { PACKAGE_PIN R3  IOSTANDARD LVCMOS33 } [get_ports led1]        ;# GPIO_LED1
set_property -dict { PACKAGE_PIN R2  IOSTANDARD LVCMOS33 } [get_ports led2]        ;# GPIO_LED2

## SPI pins are asynchronous to the core clock and pass through 3-flop synchronisers (oversampled protocol)
set_false_path -from [get_ports {rp_gpio11 rp_gpio8 rp_gpio10}]
set_false_path -to   [get_ports {rp_gpio9 rp_gpio25 led0 led1 led2}]

set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
