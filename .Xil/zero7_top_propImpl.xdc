set_property SRC_FILE_INFO {cfile:C:/Users/RICHAR~1/LSI_DE~1/constraints/zero7_cnn.xdc rfile:../../../RICHAR~1/LSI_DE~1/constraints/zero7_cnn.xdc id:1} [current_design]
set_property src_info {type:XDC file:1 line:5 export:INPUT save:INPUT read:READ} [current_design]
set_property -dict { PACKAGE_PIN B13 IOSTANDARD LVCMOS33 } [get_ports clk]
set_property src_info {type:XDC file:1 line:9 export:INPUT save:INPUT read:READ} [current_design]
set_property -dict { PACKAGE_PIN A8  IOSTANDARD LVCMOS33 } [get_ports rp_gpio11]   ;# SPI0 SCLK (Pi pin 23)
set_property src_info {type:XDC file:1 line:10 export:INPUT save:INPUT read:READ} [current_design]
set_property -dict { PACKAGE_PIN D9  IOSTANDARD LVCMOS33 } [get_ports rp_gpio8]    ;# SPI0 CE0  (Pi pin 24)
set_property src_info {type:XDC file:1 line:11 export:INPUT save:INPUT read:READ} [current_design]
set_property -dict { PACKAGE_PIN A6  IOSTANDARD LVCMOS33 } [get_ports rp_gpio10]   ;# SPI0 MOSI (Pi pin 19)
set_property src_info {type:XDC file:1 line:12 export:INPUT save:INPUT read:READ} [current_design]
set_property -dict { PACKAGE_PIN A7  IOSTANDARD LVCMOS33 } [get_ports rp_gpio9]    ;# SPI0 MISO (Pi pin 21)
set_property src_info {type:XDC file:1 line:13 export:INPUT save:INPUT read:READ} [current_design]
set_property -dict { PACKAGE_PIN C9  IOSTANDARD LVCMOS33 } [get_ports rp_gpio25]   ;# result-ready toggle (Pi pin 22)
set_property src_info {type:XDC file:1 line:16 export:INPUT save:INPUT read:READ} [current_design]
set_property -dict { PACKAGE_PIN N1  IOSTANDARD LVCMOS33 } [get_ports led0]        ;# S7_LED0
set_property src_info {type:XDC file:1 line:17 export:INPUT save:INPUT read:READ} [current_design]
set_property -dict { PACKAGE_PIN R3  IOSTANDARD LVCMOS33 } [get_ports led1]        ;# GPIO_LED1
set_property src_info {type:XDC file:1 line:18 export:INPUT save:INPUT read:READ} [current_design]
set_property -dict { PACKAGE_PIN R2  IOSTANDARD LVCMOS33 } [get_ports led2]        ;# GPIO_LED2
