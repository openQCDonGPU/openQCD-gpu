/*******************************************************************************
*
* File banner.cu
*
* based on openQCD2.4.2 Copyright (C) 2005-2023 Martin Luscher
* Copyright (C) 2020-2025 Antonio Rago and Stefan Schaefer
*
* This software is distributed under the terms of the GNU General Public
* License (GPL)
*
* Startup banner and build information.
*
* void openqcd_print_startup_banner()
*   Prints the startup banner and build revision on process 0.
*
* void openqcd_git_diff_report()
*   Prints the build-time source-change record on process 0: "clean" or
*   an encoded Git diff.
*
* Both routines require MPI to be initialized.
*
*******************************************************************************/

#include "gpu.h"
#include "openqcd_git_info.h"
extern "C" {
#include "utils.h"
}
const char *openqcd_banner =
    R"(*
*
*                                       .d88888b.   .d8888b.  8888888b.                               .d8888b.  8888888b.  888     888 
*                                      d88P" "Y88b d88P  Y88b 888  "Y88b                             d88P  Y88b 888   Y88b 888     888 
*                                      888     888 888    888 888    888                             888    888 888    888 888     888 
*   .d88b.  88888b.   .d88b.  88888b.  888     888 888        888    888       .d88b.  88888b.       888        888   d88P 888     888 
*  d88""88b 888 "88b d8P  Y8b 888 "88b 888     888 888        888    888      d88""88b 888 "88b      888  88888 8888888P"  888     888 
*  888  888 888  888 88888888 888  888 888 Y8b 888 888    888 888    888      888  888 888  888      888    888 888        888     888 
*  Y88..88P 888 d88P Y8b.     888  888 Y88b.Y8b88P Y88b  d88P 888  .d88P      Y88..88P 888  888      Y88b  d88P 888        Y88b. .d88P 
*   "Y88P"  88888P"   "Y8888  888  888  "Y888888"   "Y8888P"  8888888P"        "Y88P"  888  888       "Y8888P88 888         "Y88888P"  
*           888                               Y8b                                                                                      
*           888                                                                                                                        
*           888                                                                                                                       
*
*
)";

void openqcd_print_startup_banner() {
    if (my_rank_gpu != 0) { return; }

    message("/**************************************************************************\n");
    message("%s", openqcd_banner);
    message("*  build git commit  : %s\n", OPENQCD_GIT_COMMIT);
    message("*  build git describe: %s\n*\n", OPENQCD_GIT_DESCRIBE);
    message("**************************************************************************/\n\n");
}

void openqcd_git_diff_report() {
    message("%s\n", OPENQCD_GIT_DIRTY);
}
