#pragma once

#include "contact.h"
#include "voxels.h"

typedef struct CacheRefreshContext
{
	const b3VoxelData* voxels;
	b3VoxelQueryCache* cache;
} CacheRefreshContext;

typedef struct VoxelPairBuffer
{
	float* vMinAX;
	float* vMinAY;
	float* vMinAZ;
	float* vMinBX;
	float* vMinBY;
	float* vMinBZ;
	uint8_t* flagsA;
	uint8_t* flagsB;
	int count;
} VoxelPairBuffer;

typedef struct VoxVoxContext
{
	const b3VoxelData* voxelsA;
	const b3VoxelData* voxelsB;
	float invScale;
	float specDist;
	b3Matrix3 bToAMat;
	b3Vec3 bToAVec;
	b3Matrix3 aToBMat;
	b3Vec3 aToBVec;
	b3Vec3 extentsAInB[B3_MAX_TREE_HEIGHT];
	b3Vec3 extentsBInA[B3_MAX_TREE_HEIGHT];
	VoxelPairBuffer cornerAFaceBPairs;
	VoxelPairBuffer cornerBFaceAPairs;
	VoxelPairBuffer edgePairs;
	VoxelPairBuffer fullPairs;
} VoxVoxContext;

typedef struct VoxCollideContext
{
	b3VoxelContact* contact;

	b3LocalManifoldPoint* pointBuffer;
	int pointCount;

	b3LocalManifold* manifoldBuffer;
	int manifoldCount;

	b3Voxels voxelsA;

	union
	{
		const b3Sphere* sphereB;
		const b3Capsule* capsuleB;
		const b3HullData* hullB;
		b3Voxels voxelsB;
	};
} VoxCollideContext;

void refreshVoxCache( b3VoxelContact* contact, const b3VoxelData* voxels, b3AABB bounds );

void collideVoxSphereW4( VoxCollideContext* context, b3Transform bToA, b3Arena arena );
void collideVoxCapsuleW4( VoxCollideContext* context, b3Transform bToA, b3Arena arena );
void collideVoxHullW4( VoxCollideContext* context, b3Transform bToA, b3Arena arena );
void collideVoxVoxW4( VoxCollideContext* context, b3Transform bToA, b3Arena arena );

void collideVoxSphereW8( VoxCollideContext* context, b3Transform bToA, b3Arena arena );
void collideVoxCapsuleW8( VoxCollideContext* context, b3Transform bToA, b3Arena arena );
void collideVoxHullW8( VoxCollideContext* context, b3Transform bToA, b3Arena arena );
void collideVoxVoxW8( VoxCollideContext* context, b3Transform bToA, b3Arena arena );
