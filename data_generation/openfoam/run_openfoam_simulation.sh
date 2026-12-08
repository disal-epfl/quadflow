#!/usr/bin/env bash


### MESHING ###

# Clean directory from last runs
rm -rf constant/polyMesh
rm -rf constant/extendedFeatureEdgeMesh
rm -rf postProcessing
rm -rf logging
for n in $(seq 0 1 15); do
    rm -rf processor"$n"
done
mkdir -p logging

# Create the base mesh
blockMesh > logging/log.blockMesh 2>&1

# Extract features (mainly still useful for the body and any remaining STL refinement surfaces)
surfaceFeatureExtract > logging/log.surfaceFeatureExtract 2>&1

# Create mesh in parallel
decomposePar -force > logging/log.decomposeParMesh 2>&1
taskset -c 0,1,2,3,4,5,6,7 mpirun --bind-to none --map-by core -np 8 \
    snappyHexMesh -parallel -overwrite > logging/log.snappyHexMesh 2>&1
reconstructParMesh -constant > logging/log.reconstructParMesh.constant 2>&1

# Renumber mesh
renumberMesh -overwrite > logging/log.renumberMesh 2>&1

# Create actuator-disk cellSets / cellZones for fvOptions
topoSet > logging/log.topoSet 2>&1

# Check mesh
checkMesh -allGeometry -allTopology > logging/log.checkMesh 2>&1

# Visualize underdetermined cells
foamToVTK -time 0 -cellSet underdeterminedCells -noPointValues



### SIMULATION ###

# Delete old runs and create initial condition folder
rm -rf postProcessing
rm -rf monitorPlots
rm -rf dynamicCode
rm -rf 0
rm -rf VTK
for n in $(seq 0 1 15); do
    rm -rf processor"$n"
done
cp -R ./0.orig ./0

# Decompose parts to run them in parallel (force overwrite old files)
decomposePar -force > logging/log.decomposePar 2>&1

# Calculate an divergence-free initial field
potentialFoam > logging/log.potentialFoam 2>&1

# Run transient simulation on multiple cores in parallel
taskset -c 0,1,2,3,4,5,6,7 mpirun --bind-to none --map-by core -np 8 \
         pimpleFoam -parallel > logging/log.pimpleFoam 2>&1