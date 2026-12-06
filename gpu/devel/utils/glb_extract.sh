#!/bin/bash

usage() { echo -e "Usage: $0 -g <globalfile>  <-n|-p <infile> [-b <bc>] [-c <cnfgname>][-s <isw>]> \n\t-n: returns the number of mpi processes needed\n\t-p <infile>: overwrites sap and dfl block on the input file\n\t-b <bctype>: overwrites bc (only 1 or 3) conditions on the input file\n\t-c <runname>: overwrites the run name (and cofn) the input file\n\t-s <sw type>: overwrites isw (only 0 or 1) conditions on the input file" 1>&2; exit 1; }

nopt=0
popt=0
gopt=0
bopt=0
sopt=0
copt=0

while getopts "np:g:b:s:c:h" o
do
    case "${o}" in
	n)
            nopt=1
            OPT=${o}
            ;;
	p)
            popt=1
            OPT=${o}
            INFILE=${OPTARG}
            [ ! -f $INFILE ] && usage
            ;;	
	c)
            copt=1
            OPT=${o}
            RUNNAME=${OPTARG}
            ;;	
	g)
            gopt=1
            GLBFILE=${OPTARG}
            [ ! -f $GLBFILE ] && usage
            ;;
	b)      
            bopt=1
            BC=${OPTARG}
            ! [[ "$BC" =~ ^(0|1|2|3)$ ]] && usage 
            ;;
	s)      
            sopt=1
            SW=${OPTARG}
            ! [[ "$SW" =~ ^(0|1)$ ]] && usage 
            ;;
	h)
            usage
            ;;
	*)
            usage
            ;;
    esac
done
shift $((OPTIND-1))
(( gopt != 1 )) && usage
(( nopt == 1 )) && (( popt == 1 || copt == 1 || bopt ==1 || sopt ==1 )) && usage




if ((nopt == 1 ))
then 
    awk '{  if(!np){np=1} ;
            if( $0 ~ "NPROC[0-3] [0-9]+$")
                { np*=$3} }
            END{print np}' $GLBFILE
fi

if ((popt == 1 ))
then
    DEFINES=$(grep -E "#define SAPBS|#define DFLBS|#define Ns_GPU"  $GLBFILE | awk '{print($2"="$3)}')
    for i in $DEFINES ; 
    do 
        declare -x $i ; 
    done

    awk -v Ns="$Ns_GPU" \
        -v dflbs="$DFLBS0 $DFLBS1 $DFLBS2 $DFLBS3" \
        -v sapbs="$SAPBS0 $SAPBS1 $SAPBS2 $SAPBS3" '
        BEGIN { seen_dfl=0; seen_sap=0 }

        /\[Deflation subspace\]/ { dflflag=1; sapflag=0; seen_dfl=1 }
        /\[SAP\]/                { sapflag=1; dflflag=0; seen_sap=1 }
        /^[[:space:]]*Ns/                    { print "Ns          ", Ns; next }
        /^[[:space:]]*bs / {
            if (dflflag) print "bs          ", dflbs
            else if (sapflag) print "bs          ", sapbs
            dflflag=0; sapflag=0
            next
        }
        { print }

        END {
            if (!seen_dfl) {
                print "[Deflation subspace]"
                print "Ns          ", Ns
                print "bs          ", dflbs
            }
            if (!seen_sap) {
                print "[SAP]"
                print "bs          ", sapbs
            }
        }
    ' "$INFILE" > "${INFILE}_tmp"

    mv ${INFILE}_tmp $INFILE
    
fi

if ((bopt == 1 ))
then
awk -v bc="$BC" "
    BEGIN { seen_bc=0 }
    /\[.*\]/{ seen_bc=0 }
    /\[Boundary conditions\]/ { seen_bc=1 ; next }
    /^[[:space:]]*type/ { if (seen_bc) next }
    /^[[:space:]]*theta/ { if (seen_bc) next }
    /^[[:space:]]*cG/ { if (seen_bc) next }
    /^[[:space:]]*cG'/ { if (seen_bc) next }
    /^[[:space:]]*cF/ { if (seen_bc) next }
    /^[[:space:]]*cF'/ { if (seen_bc) next }
    /^[[:space:]]*phi/ { if (seen_bc) next }
    /^[[:space:]]*phi'/ { if (seen_bc) next }
    { print }

    END {
        print \"\n[Boundary conditions]\"
        print \"type          \" , bc
        print \"theta        0.0 0.0 0.0\"
        print \"phi          0.12 -0.56\"
        print \"phi'         0.92 0.76\"
        print \"cG           1.\"
        print \"cF           1.\"
    }
" "$INFILE" > "${INFILE}_tmp"
mv "${INFILE}_tmp" "$INFILE"

fi


if ((sopt == 1 ))
then
awk -v sw="$SW" "
    BEGIN { seen_isw=0 }
    /\[.*\]/{ seen_isw=0 }
    /\[Lattice parameters\]/ { seen_isw=1 }
    /^[[:space:]]*isw / {
            if (seen_isw) print \"isw          \", sw
            next
        }
    { print }

" "$INFILE" > "${INFILE}_tmp"
mv "${INFILE}_tmp" "$INFILE"

fi


if ((copt == 1 ))
then
awk -v run="$RUNNAME" "
    BEGIN { seen_runname=0 }
    /\[.*\]/{ seen_runname=0 }
    /\[Run name\]/ { seen_runname=1 }
    /^[[:space:]]*name/ {
        if (seen_runname) print \"name         \"run
        next
    }
    { print }

" "$INFILE" > "${INFILE}_tmp"
mv "${INFILE}_tmp" "$INFILE"

fi