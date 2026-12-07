#pragma once

#include "box3d/types.h"

// This is an artifically high limit on tree height, used for fixed-size arrays in the voxel creation code.
// Each level of the tree is a 4x4x4 voxel volume, so a tree height of 12 would represent a 4^12 = 16 million voxel wide
// volume, which is obviously beyond practical limits for a voxel shape. It's oversized so that we have some extra space
// in the stack to avoid some branching logic in the voxel creation code. Most voxel shapes are likely to be within a
// tree height of around 5, which is 1024 voxels wide. With Teardown-scale 10cm voxels, that's 102.4 meters across,
// roughly the size of a football field (either kind). 4^12 would be 1.6 million meters, which is roughly 1000 miles, or
// nearly 4 times the length of the grand canyon. But I would walk 500 miles, and I would walk 500 more...
#define B3_MAX_TREE_HEIGHT 12

// 3D unsigned integer vector for voxel coordinates
typedef struct b3Uint3
{
	uint32_t x, y, z;
} b3Uint3;

static inline const b3VoxelNodeExt* getVoxelNodeExt( const b3VoxelData* voxels, const b3VoxelNode* node ) {
	return (b3VoxelNodeExt*)( (uint8_t*)voxels + voxels->extOffset + node->extOffset );
}

// Clip the query bounds to the voxel grid bounds
static inline b3AABB computeVoxelBounds( const b3VoxelData* voxels, b3Vec3 lower, b3Vec3 upper )
{
	b3Vec3 lowerBound = b3Max( b3Floor( lower ), voxels->bounds.lowerBound );
	b3Vec3 upperBound = b3Min( b3Ceil( upper ), voxels->bounds.upperBound );
	return (b3AABB){ lowerBound, upperBound };
}

// Filter the occupancy bits of a voxel node based on the query bounds at the given height.
static inline uint64_t filterOccupancy( uint64_t occupancy, b3Uint3 node, b3Uint3 lower, b3Uint3 upper, int height )
{
	// LUTS for filtering occupancy bits based on the min and max bounds of the query AABB.
	// The values in the LUTs represent all bits that are valid for the given min and max of that axis.
	// AND-ing these together results in a mask where only bits that are inside the query bounds are 1.
	static const uint64_t LUT_X[4][4] = {
		// max = 0               max = 1               max = 2               max = 3
		{ 0x1111111111111111ULL, 0x3333333333333333ULL, 0x7777777777777777ULL, 0xFFFFFFFFFFFFFFFFULL }, // min = 0
		{ 0x0000000000000000ULL, 0x2222222222222222ULL, 0x6666666666666666ULL, 0xEEEEEEEEEEEEEEEEULL }, // min = 1
		{ 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4444444444444444ULL, 0xCCCCCCCCCCCCCCCCULL }, // min = 2
		{ 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8888888888888888ULL }	// min = 3
	};
	static const uint64_t LUT_Y[4][4] = {
		// max = 0               max = 1               max = 2               max = 3
		{ 0x000F000F000F000FULL, 0x00FF00FF00FF00FFULL, 0x0FFF0FFF0FFF0FFFULL, 0xFFFFFFFFFFFFFFFFULL }, // min = 0
		{ 0x0000000000000000ULL, 0x00F000F000F000F0ULL, 0x0FF00FF00FF00FF0ULL, 0xFFF0FFF0FFF0FFF0ULL }, // min = 1
		{ 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0F000F000F000F00ULL, 0xFF00FF00FF00FF00ULL }, // min = 2
		{ 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xF000F000F000F000ULL }	// min = 3
	};
	static const uint64_t LUT_Z[4][4] = {
		// max = 0               max = 1               max = 2               max = 3
		{ 0x000000000000FFFFULL, 0x00000000FFFFFFFFULL, 0x0000FFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL }, // min = 0
		{ 0x0000000000000000ULL, 0x00000000FFFF0000ULL, 0x0000FFFFFFFF0000ULL, 0xFFFFFFFFFFFF0000ULL }, // min = 1
		{ 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000FFFF00000000ULL, 0xFFFFFFFF00000000ULL }, // min = 2
		{ 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xFFFF000000000000ULL }	// min = 3
	};

	// compute the min and max values for the node at this height
	b3Uint3 nodeMin = { node.x >> ( height * 2 ), node.y >> ( height * 2 ), node.z >> ( height * 2 ) };
	b3Uint3 nodeMax = { nodeMin.x + 3, nodeMin.y + 3, nodeMin.z + 3 };
	b3Uint3 localLower = { lower.x >> ( height * 2 ), lower.y >> ( height * 2 ), lower.z >> ( height * 2 ) };
	b3Uint3 localUpper = { upper.x >> ( height * 2 ), upper.y >> ( height * 2 ), upper.z >> ( height * 2 ) };
	b3Uint3 localMin = { b3MaxInt( nodeMin.x, localLower.x ) & 0x3, b3MaxInt( nodeMin.y, localLower.y ) & 0x3,
						 b3MaxInt( nodeMin.z, localLower.z ) & 0x3 };
	b3Uint3 localMax = { b3MinInt( nodeMax.x, localUpper.x ) & 0x3, b3MinInt( nodeMax.y, localUpper.y ) & 0x3,
						 b3MinInt( nodeMax.z, localUpper.z ) & 0x3 };

	// index the LUTs by the local min and max values to get the occupancy masks for each axis
	uint64_t xMask = LUT_X[localMin.x][localMax.x];
	uint64_t yMask = LUT_Y[localMin.y][localMax.y];
	uint64_t zMask = LUT_Z[localMin.z][localMax.z];

	// combine the masks and filter the occupancy bits
	return occupancy & xMask & yMask & zMask;
}
