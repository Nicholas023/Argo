@rem Native Ampere images plus PTX for compatible newer devices.
set "VELA_ARCH=-gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_86,code=compute_86"
exit /b 0
