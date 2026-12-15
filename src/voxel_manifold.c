// SPDX-FileCopyrightText: 2026 Ethan Rutherford
// SPDX-License-Identifier: MIT

// a note about boundary checks within this file; when checking against voxel boundaries, we treat inside as
// min <= inside < max. This is so that contacts that land on the boundary between multiple voxels will
// avoid duplicating the contact point on each voxel; only one voxel will "see" the contact position and add
// it as a contact point, ensuring that we avoid duplicated contact points.

#include "voxel_manifold.h"

#include "bits.h"
#include "manifold.h"
#include "physics_world.h"
#include "reduce_cluster.h"
#include "shape.h"
#include "simd.h"
#include "voxels.h"

#define CACHE_SOA_PADDING 8
#define MANIFOLD_BUFFER_CAPACITY 64
#define POINT_BUFFER_CAPACITY 256
#define POINT_RECYCLE_TOL_2 ( B3_LINEAR_SLOP * B3_LINEAR_SLOP )

// helper for extracting floats/ints from SIMD lanes or vector components.
#define FLT( v, i ) ( ( (float*)&( v ) )[i] )
#define INT( v, i ) ( ( (int*)&( v ) )[i] )
#define COLUMN( mat, i ) ( ( (b3Vec3*)&( mat ) )[i] )

static const uint32_t axisNeighbors[3][2] = {
	{ b3_negXNeighbor, b3_posXNeighbor },
	{ b3_negYNeighbor, b3_posYNeighbor },
	{ b3_negZNeighbor, b3_posZNeighbor },
};

static b3Vec3 transformPointMat( b3Matrix3 mat, b3Vec3 t, b3Vec3 p )
{
	return b3Add( b3MulMV( mat, p ), t );
}

static void cacheRefreshCallback( uint64_t code, uint32_t index, void* context )
{
	CacheRefreshContext* ctx = (CacheRefreshContext*)context;

	uint32_t voxelFlags = b3GetVoxelAttrs( ctx->voxels )[index].flags;

	// skip occluded voxels, we only want to gather surface voxels
	if ( ( voxelFlags & b3_voxOccludedMask ) == b3_voxOccludedMask )
		return;

	*( ctx->cache->vMinX + ctx->cache->count ) = (float)b3DecodeVoxelX( code );
	*( ctx->cache->vMinY + ctx->cache->count ) = (float)b3DecodeVoxelY( code );
	*( ctx->cache->vMinZ + ctx->cache->count ) = (float)b3DecodeVoxelZ( code );
	*( ctx->cache->flags + ctx->cache->count ) = voxelFlags;
	ctx->cache->count++;
}

void refreshVoxCache( b3VoxelContact* contact, const b3VoxelData* voxels, b3AABB bounds )
{
	// if the bounds are inside the cached bounds, we're done
	if ( b3AABB_Contains( contact->queryBounds, bounds ) )
		return;

	// compute maximum possible voxels returned.
	int maxVoxels =
		(int)( ( bounds.upperBound.x - bounds.lowerBound.x ) * ( bounds.upperBound.y - bounds.lowerBound.y ) *
			   ( bounds.upperBound.z - bounds.lowerBound.z ) );
	maxVoxels = ( maxVoxels + CACHE_SOA_PADDING - 1 ) & ~( CACHE_SOA_PADDING - 1 );

	// clear the cache and reserve space for the maximum possible voxels
	b3VoxelQueryCache* cache = &contact->queryCache;
	contact->queryBounds = bounds;
	cache->count = 0;
	if ( cache->capacity < maxVoxels )
	{
		b3Free( cache->vMinX, cache->capacity * sizeof( float ) );
		b3Free( cache->vMinY, cache->capacity * sizeof( float ) );
		b3Free( cache->vMinZ, cache->capacity * sizeof( float ) );
		b3Free( cache->flags, cache->capacity * sizeof( uint32_t ) );
		cache->vMinX = b3Alloc( maxVoxels * sizeof( float ) );
		cache->vMinY = b3Alloc( maxVoxels * sizeof( float ) );
		cache->vMinZ = b3Alloc( maxVoxels * sizeof( float ) );
		cache->flags = b3Alloc( maxVoxels * sizeof( uint32_t ) );
		cache->capacity = maxVoxels;
	}

	CacheRefreshContext ctx = { .voxels = voxels, .cache = cache };
	b3QueryVoxels( voxels, bounds, cacheRefreshCallback, &ctx );
}

static void collideVoxSphere( VoxCollideContext* context, b3Transform bToA, b3Arena arena )
{
#if defined( B3_SIMD_HAS_WIDTH_8 )
	if ( b3GetSIMDWidth() == 8 )
	{
		collideVoxSphereW8( context, bToA, arena );
		return;
	}
#endif

	collideVoxSphereW4( context, bToA, arena );
}

static uint32_t getNeighborMask( const b3Vec3 candidate, const b3Vec3 voxMin, const b3Vec3 voxMax )
{
	// this is effectively an AABB SAT test, resulting in a mask of the separating axes.
	// if a voxel has a neighbor along a separating axis, that neighbor is closer to the candidate point.
	// An extra bonus, this also filters out any contact points which would have a normal pointed into
	// a neighboring voxel, which is not a valid contact point for collision resolution.
	uint32_t neighborMask = 0;
	neighborMask |= candidate.x < voxMin.x ? b3_negXNeighbor : 0;
	neighborMask |= candidate.x >= voxMax.x ? b3_posXNeighbor : 0;
	neighborMask |= candidate.y < voxMin.y ? b3_negYNeighbor : 0;
	neighborMask |= candidate.y >= voxMax.y ? b3_posYNeighbor : 0;
	neighborMask |= candidate.z < voxMin.z ? b3_negZNeighbor : 0;
	neighborMask |= candidate.z >= voxMax.z ? b3_posZNeighbor : 0;
	return neighborMask;
}

static void collideVoxCapsule( VoxCollideContext* context, b3Transform bToA, b3Arena arena )
{
	// This will probably be used when we simd
	B3_UNUSED( arena );

	// get the center, radius, and speculative distance of the capsule in voxel space/scale
	const b3Voxels voxelsA = context->voxelsA;
	float invScale = 1.0f / voxelsA.scale;
	float specDist = B3_SPECULATIVE_DISTANCE * invScale;
	float radius = context->capsuleB->radius * invScale;
	float maxDistSqr = ( radius + specDist ) * ( radius + specDist );
	b3Vec3 center1 = b3MulSV( invScale, b3TransformPoint( bToA, context->capsuleB->center1 ) );
	b3Vec3 center2 = b3MulSV( invScale, b3TransformPoint( bToA, context->capsuleB->center2 ) );
	b3Vec3 dir = b3Sub( center2, center1 );

	// compute the query bounds for the voxel grid. This is the AABB of the capsule expanded by the speculative
	// distance.
	b3Vec3 extent = b3Vec3Of( radius + specDist );
	b3Vec3 capsuleMin = b3Min( center1, center2 );
	b3Vec3 capsuleMax = b3Max( center1, center2 );
	b3AABB queryBounds = computeVoxelBounds( voxelsA.data, b3Sub( capsuleMin, extent ), b3Add( capsuleMax, extent ) );

	// refresh the voxel cache
	refreshVoxCache( context->contact, voxelsA.data, queryBounds );

	b3VoxelQueryCache* cache = &context->contact->queryCache;
	for ( int i = 0; i < cache->count; i++ )
	{
		b3Vec3 voxMin = { cache->vMinX[i], cache->vMinY[i], cache->vMinZ[i] };
		b3Vec3 voxMax = b3Add( voxMin, b3Vec3Of( 1.0f ) );
		uint32_t flags = cache->flags[i];

		// similar to the sphere case, we can skip voxels that are coplanar with nearer voxels
		// in this case, we're actually using the bounding box of the capsule segment, rather than a
		// single point, which is a conservative check that may miss some voxels that could be skipped.
		// However, this can prevent computing the closest point calculation below.
		uint32_t neighborMask = 0;
		neighborMask |= b3MaxFloat( center1.x, center2.x ) < voxMin.x ? b3_negXNeighbor : 0;
		neighborMask |= b3MinFloat( center1.x, center2.x ) >= voxMax.x ? b3_posXNeighbor : 0;
		neighborMask |= b3MaxFloat( center1.y, center2.y ) < voxMin.y ? b3_negYNeighbor : 0;
		neighborMask |= b3MinFloat( center1.y, center2.y ) >= voxMax.y ? b3_posYNeighbor : 0;
		neighborMask |= b3MaxFloat( center1.z, center2.z ) < voxMin.z ? b3_negZNeighbor : 0;
		neighborMask |= b3MinFloat( center1.z, center2.z ) >= voxMax.z ? b3_posZNeighbor : 0;
		if ( ( flags & neighborMask ) != 0 )
			continue;

		// find the closest point between the capsule segment and the voxel bounding box
		float segLengthSqr = b3LengthSquared( dir );
		b3Vec3 clip1 = b3Clamp( center1, voxMin, voxMax );
		b3Vec3 clip2 = b3Clamp( center2, voxMin, voxMax );
		float distSqr1 = b3LengthSquared( b3Sub( center1, clip1 ) );
		float distSqr2 = b3LengthSquared( b3Sub( center2, clip2 ) );
		float t = b3ClampFloat( b3Dot( b3Sub( clip1, center1 ), dir ) / segLengthSqr, 0.0f, 1.0f );
		b3Vec3 segProj = b3Add( center1, b3MulSV( t, dir ) );
		b3Vec3 voxProj = b3Clamp( segProj, voxMin, voxMax );
		float dist3Sqr = b3LengthSquared( b3Sub( segProj, voxProj ) );

		b3Vec3 closestSeg, closestVox;
		float distSqr;
		if ( dist3Sqr <= distSqr1 && dist3Sqr <= distSqr2 )
		{
			closestSeg = segProj;
			closestVox = voxProj;
			distSqr = dist3Sqr;
		}
		else if ( distSqr1 <= distSqr2 )
		{
			closestSeg = center1;
			closestVox = clip1;
			distSqr = distSqr1;
		}
		else
		{
			closestSeg = center2;
			closestVox = clip2;
			distSqr = distSqr2;
		}

		// if closest point is too far from the voxel, skip this voxel
		if ( distSqr > maxDistSqr )
			continue;

		// detect if the capsule is near parallel with the reference face
		b3Vec3 delta = b3Sub( closestSeg, closestVox );
		b3Vec3 absDelta = b3Abs( delta );
		int maxAxis =
			absDelta.x > absDelta.y ? ( absDelta.x > absDelta.z ? 0 : 2 ) : ( absDelta.y > absDelta.z ? 1 : 2 );
		float maxDelta = FLT( absDelta, maxAxis );
		float epsSqr = distSqr * 0.998f * 0.998f;

		// check for multiple contact points due to near parallelism
		if ( maxDelta * maxDelta > epsSqr )
		{
			// get the normal of the reference face
			b3Vec3 faceNormal = (b3Vec3){ 0.0f, 0.0f, 0.0f };
			FLT( faceNormal, maxAxis ) = copysignf( 1.0f, FLT( delta, maxAxis ) );
			int altAxisA = ( maxAxis + 1 ) % 3;
			int altAxisB = ( maxAxis + 2 ) % 3;
			float t1 = 0.0f, t2 = 1.0f;

			// prepare the local manifold
			b3LocalManifold* m = context->manifoldBuffer + context->manifoldCount;
			m->normal = faceNormal;
			m->points = context->pointBuffer + context->pointCount;
			m->pointCount = 0;

			// clip center1 to the reference face
			{
				float minA = FLT( voxMin, altAxisA );
				float maxA = FLT( voxMax, altAxisA );
				float vA1 = FLT( center1, altAxisA );
				float vA2 = FLT( center2, altAxisA );
				float dA = vA2 - vA1;
				if ( vA1 < minA )
				{
					float tn = ( minA - vA1 ) / dA;
					t1 = b3MaxFloat( t1, tn );
				}
				else if ( vA1 > maxA )
				{
					float tn = ( vA1 - maxA ) / dA;
					t1 = b3MaxFloat( t1, tn );
				}

				float minB = FLT( voxMin, altAxisB );
				float maxB = FLT( voxMax, altAxisB );
				float vB1 = FLT( center1, altAxisB );
				float vB2 = FLT( center2, altAxisB );
				float dB = vB2 - vB1;
				if ( vB1 < minB )
				{
					float tn = ( minB - vB1 ) / dB;
					t1 = b3MaxFloat( t1, tn );
				}
				else if ( vB1 > maxB )
				{
					float tn = ( vB1 - maxB ) / dB;
					t1 = b3MaxFloat( t1, tn );
				}

				b3Vec3 cp1 = b3Add( center1, b3MulSV( t1, dir ) );

				// do a neighbor test along the edge of the face this point was clipped to
				uint32_t neighborMask1 = 0;
				if ( t1 > 0.0f )
				{
					neighborMask1 |= cp1.x == voxMax.x ? b3_posXNeighbor : 0;
					neighborMask1 |= cp1.x == voxMin.x ? b3_negXNeighbor : 0;
					neighborMask1 |= cp1.y == voxMax.y ? b3_posYNeighbor : 0;
					neighborMask1 |= cp1.y == voxMin.y ? b3_negYNeighbor : 0;
					neighborMask1 |= cp1.z == voxMax.z ? b3_posZNeighbor : 0;
					neighborMask1 |= cp1.z == voxMin.z ? b3_negZNeighbor : 0;
				}

				if ( ( flags & neighborMask1 ) == 0 )
				{
					// add a candidate point for the contact
					b3Vec3 vp1 = b3Clamp( cp1, voxMin, voxMax );
					b3Vec3 d = b3Sub( cp1, vp1 );
					float distSqrn = b3LengthSquared( d );

					b3Vec3 capsulePt = b3Sub( cp1, b3MulSV( radius, faceNormal ) );
					b3Vec3 point = b3MulSV( 0.5f, b3Add( capsulePt, vp1 ) );

					m->points[m->pointCount].point = b3MulSV( voxelsA.scale, point );
					m->points[m->pointCount].separation = ( sqrtf( distSqrn ) - radius ) * voxelsA.scale;
					m->pointCount++;
					context->pointCount++;
				}
			}

			// clip center2 to the reference face
			{
				float minA = FLT( voxMin, altAxisA );
				float maxA = FLT( voxMax, altAxisA );
				float vA1 = FLT( center1, altAxisA );
				float vA2 = FLT( center2, altAxisA );
				float dA = vA2 - vA1;
				if ( vA2 < minA )
				{
					float tn = 1.0f - ( minA - vA2 ) / dA;
					t2 = b3MinFloat( t2, tn );
				}
				else if ( vA2 > maxA )
				{
					float tn = 1.0f - ( vA2 - maxA ) / dA;
					t2 = b3MinFloat( t2, tn );
				}

				float minB = FLT( voxMin, altAxisB );
				float maxB = FLT( voxMax, altAxisB );
				float vB1 = FLT( center1, altAxisB );
				float vB2 = FLT( center2, altAxisB );
				float dB = vB2 - vB1;
				if ( vB2 < minB )
				{
					float tn = 1.0f - ( minB - vB2 ) / dB;
					t2 = b3MinFloat( t2, tn );
				}
				else if ( vB2 > maxB )
				{
					float tn = 1.0f - ( vB2 - maxB ) / dB;
					t2 = b3MinFloat( t2, tn );
				}

				// if t1 and t2 are effectively the same, don't add a second contact point
				if ( fabsf( t2 - t1 ) < FLT_EPSILON )
				{
					continue;
				}

				b3Vec3 cp2 = b3Add( center1, b3MulSV( t2, dir ) );

				uint32_t neighborMask2 = 0;
				if ( t2 < 1.0f )
				{
					neighborMask2 |= cp2.x == voxMax.x ? b3_posXNeighbor : 0;
					neighborMask2 |= cp2.x == voxMin.x ? b3_negXNeighbor : 0;
					neighborMask2 |= cp2.y == voxMax.y ? b3_posYNeighbor : 0;
					neighborMask2 |= cp2.y == voxMin.y ? b3_negYNeighbor : 0;
					neighborMask2 |= cp2.z == voxMax.z ? b3_posZNeighbor : 0;
					neighborMask2 |= cp2.z == voxMin.z ? b3_negZNeighbor : 0;
				}

				if ( ( flags & neighborMask2 ) == 0 )
				{
					// add a candidate point for the contact
					b3Vec3 vp2 = b3Clamp( cp2, voxMin, voxMax );
					b3Vec3 d = b3Sub( cp2, vp2 );
					float distSqrn = b3LengthSquared( d );

					b3Vec3 capsulePt = b3Sub( cp2, b3MulSV( radius, faceNormal ) );
					b3Vec3 point = b3MulSV( 0.5f, b3Add( capsulePt, vp2 ) );

					m->points[m->pointCount].point = b3MulSV( voxelsA.scale, point );
					m->points[m->pointCount].separation = ( sqrtf( distSqrn ) - radius ) * voxelsA.scale;
					m->pointCount++;
					context->pointCount++;
				}
			}

			if ( m->pointCount > 0 )
				context->manifoldCount++;

			continue;
		}

		// if there's a closer neighbor voxel, skip
		neighborMask = getNeighborMask( closestSeg, voxMin, voxMax );
		if ( ( flags & neighborMask ) != 0 )
			continue;

		float dist = sqrtf( distSqr );
		b3Vec3 normal = b3MulSV( 1.0f / dist, delta );
		b3Vec3 closestCaps = b3Sub( closestSeg, b3MulSV( radius, normal ) );
		b3Vec3 point = b3MulSV( 0.5f, b3Add( closestCaps, closestVox ) );

		// add a candidate point for the contact
		b3LocalManifold* m = context->manifoldBuffer + context->manifoldCount++;
		m->normal = normal;
		m->points = context->pointBuffer + context->pointCount++;
		m->pointCount = 1;

		m->points[0].point = b3MulSV( voxelsA.scale, point );
		m->points[0].separation = ( dist - radius ) * voxelsA.scale;
	}
}

static inline bool voxFacesVsHullSAT( b3Vec3 voxMin, b3Vec3 voxMax, uint32_t flags, b3AABB hullAABB, float specDist,
									  float* bestSep, b3Vec3* bestNormal, int* normalAxis )
{
	// box face axis separation is just the distance between the voxel faces and the corresponding hull AABB faces.
	float sepNegX = voxMin.x - hullAABB.upperBound.x;
	float sepPosX = hullAABB.lowerBound.x - voxMax.x;
	bool hasNegXNeighbor = flags & b3_negXNeighbor;
	bool hasPosXNeighbor = flags & b3_posXNeighbor;
	float tolNegX = hasNegXNeighbor ? 0.0f : specDist;
	float tolPosX = hasPosXNeighbor ? 0.0f : specDist;
	if ( sepPosX > tolPosX || sepNegX > tolNegX )
		return true;

	float sepNegY = voxMin.y - hullAABB.upperBound.y;
	float sepPosY = hullAABB.lowerBound.y - voxMax.y;
	bool hasNegYNeighbor = flags & b3_negYNeighbor;
	bool hasPosYNeighbor = flags & b3_posYNeighbor;
	float tolPosY = hasPosYNeighbor ? 0.0f : specDist;
	float tolNegY = hasNegYNeighbor ? 0.0f : specDist;
	if ( sepPosY > tolPosY || sepNegY > tolNegY )
		return true;

	float sepNegZ = voxMin.z - hullAABB.upperBound.z;
	float sepPosZ = hullAABB.lowerBound.z - voxMax.z;
	bool hasNegZNeighbor = flags & b3_negZNeighbor;
	bool hasPosZNeighbor = flags & b3_posZNeighbor;
	float tolPosZ = hasPosZNeighbor ? 0.0f : specDist;
	float tolNegZ = hasNegZNeighbor ? 0.0f : specDist;
	if ( sepPosZ > tolPosZ || sepNegZ > tolNegZ )
		return true;

	if ( !hasNegXNeighbor && sepNegX > *bestSep )
	{
		*bestSep = sepNegX;
		*bestNormal = (b3Vec3){ -1.0f, 0.0f, 0.0f };
		*normalAxis = 0;
	}
	if ( !hasPosXNeighbor && sepPosX > *bestSep )
	{
		*bestSep = sepPosX;
		*bestNormal = (b3Vec3){ 1.0f, 0.0f, 0.0f };
		*normalAxis = 0;
	}
	if ( !hasNegYNeighbor && sepNegY > *bestSep )
	{
		*bestSep = sepNegY;
		*bestNormal = (b3Vec3){ 0.0f, -1.0f, 0.0f };
		*normalAxis = 1;
	}
	if ( !hasPosYNeighbor && sepPosY > *bestSep )
	{
		*bestSep = sepPosY;
		*bestNormal = (b3Vec3){ 0.0f, 1.0f, 0.0f };
		*normalAxis = 1;
	}
	if ( !hasNegZNeighbor && sepNegZ > *bestSep )
	{
		*bestSep = sepNegZ;
		*bestNormal = (b3Vec3){ 0.0f, 0.0f, -1.0f };
		*normalAxis = 2;
	}
	if ( !hasPosZNeighbor && sepPosZ > *bestSep )
	{
		*bestSep = sepPosZ;
		*bestNormal = (b3Vec3){ 0.0f, 0.0f, 1.0f };
		*normalAxis = 2;
	}

	return false;
}

static inline bool hullFacesVsVoxSAT( b3Vec3 voxCenter, b3Vec3* supportDirs, b3Vec3* supportOffsets, uint32_t flags,
									  const b3Plane* hullPlanes, int count, float* bestSep, int* bestFaceIndex )
{
	for ( int i = 0; i < count; i++ )
	{
		b3Plane face = hullPlanes[i];

		// get OBB support
		b3Vec3 support = b3Add( voxCenter, supportOffsets[i] );

		// compute plane separation
		float sep = b3Dot( face.normal, support ) - face.offset;
		if ( sep > B3_SPECULATIVE_DISTANCE )
			return true;

		// check flags to see if this support face should be a candidate for MTV
		b3Vec3 supportDir = supportDirs[i];
		b3Vec3 absDir = b3Abs( supportDir );
		int supportAxis = absDir.x > absDir.y ? ( absDir.x > absDir.z ? 0 : 2 ) : ( absDir.y > absDir.z ? 1 : 2 );
		uint32_t supportMask = axisNeighbors[supportAxis][FLT( supportDir, supportAxis ) >= 0.0f];
		if ( ( flags & supportMask ) == 0 && sep > *bestSep )
		{
			*bestSep = sep;
			*bestFaceIndex = i;
		}
	}

	return false;
}

static inline bool voxEdgesVsHullSAT( b3Vec3 voxCenter, uint32_t flags, const b3HullHalfEdge* edges, int count,
									  b3Vec3* edgeDirs, b3Vec3* offsets, b3Vec3* hullPoints, float specDist,
									  float* bestSep, int* bestEdgeIndex, int* bestAxis )
{
	for ( int i = 0; i < count; i += 2 )
	{
		const b3HullHalfEdge* edge = edges + i;
		b3Vec3 bv0 = hullPoints[edge->origin];

		for ( int axis = 0; axis < 3; axis++ )
		{
			int altAxis0 = ( axis + 1 ) % 3;
			int altAxis1 = ( axis + 2 ) % 3;

			// skip axes our pre-computation marked as non-separating/near-parallel
			b3Vec3 normal = edgeDirs[( i / 2 ) * 3 + axis];
			if ( fabsf( normal.x ) + fabsf( normal.y ) + fabsf( normal.z ) == 0.0f )
				continue;

			b3Vec3 offset = offsets[( i / 2 ) * 3 + axis];
			b3Vec3 av0 = b3Add( voxCenter, offset );

			// check separation from voxel edge to hull edge along this axis
			float sep = -b3Dot( normal, b3Sub( av0, bv0 ) );
			if ( sep > specDist )
				return true;

			if ( sep > *bestSep )
			{
				// check neighbor flags to see if this is a valid contact edge
				int mask = 0;
				mask = mask | axisNeighbors[altAxis0][FLT( offset, altAxis0 ) >= 0.0f];
				mask = mask | axisNeighbors[altAxis1][FLT( offset, altAxis1 ) >= 0.0f];
				if ( ( flags & mask ) == 0 )
				{
					*bestSep = sep;
					*bestEdgeIndex = i;
					*bestAxis = axis;
				}
			}
		}
	}

	return false;
}

// copy of getSupportWide from convex_manifold.c
#define B3_HULL_BIT_COUNT 7
static inline int b3GetSupportWide( b3Vec3 normal, const float* vx, const float* vy, const float* vz, int n,
									float bias )
{
	const b3Vec3W4 normalW = b3SplatVW4( normal );
	const b3FloatW4 biasV = b3SplatW4( bias );

	// Start the minimum at a large value.
	b3FloatW4 minValue = b3SplatW4( INFINITY );

	// Tail lanes hold vertex 0 with index bits >= vertexCount, so they never become the min value.
	for ( int i = 0; i < n; i += 4 )
	{
		b3Vec3W4 v = b3LoadVW4( vx + i, vy + i, vz + i );
		b3FloatW4 d = b3DotW4( normalW, v );

		// This is always positive.
		b3FloatW4 value = b3SubW4( biasV, d );
		b3FloatW4 augmentedValue = b3EmbedIndexW4( value, i, B3_HULL_BIT_COUNT );
		minValue = b3MinW4( minValue, augmentedValue );
	}

	// One horizontal min, the winning lane's value and index bits ride through.
	return b3MinIndexW4( minValue, B3_HULL_BIT_COUNT );
}

static void collideVoxHull( VoxCollideContext* context, b3Transform bToA, b3Arena arena )
{
	b3Matrix3 bToAMat = b3MakeMatrixFromQuat( bToA.q );
	b3Matrix3 aToBMat = b3Transpose( bToAMat );
	b3Vec3 aToBVec = b3MulMV( aToBMat, b3Neg( bToA.p ) );

	const b3Voxels voxelsA = context->voxelsA;
	const b3HullData* hullB = context->hullB;
	float invScale = 1.0f / voxelsA.scale;
	float specDist = B3_SPECULATIVE_DISTANCE * invScale;
	float edgeTolerance = B3_LINEAR_SLOP * invScale;
	b3Vec3 hullCenter = b3MulSV( invScale, transformPointMat( bToAMat, bToA.p, hullB->center ) );

	// compute the query bounds for the voxel grid. This is the AABB of the hull expanded by the
	// speculative distance.
	b3AABB hullAABB = b3ComputeHullAABB( hullB, bToA );
	hullAABB.lowerBound = b3MulSV( invScale, hullAABB.lowerBound );
	hullAABB.upperBound = b3MulSV( invScale, hullAABB.upperBound );
	b3AABB inflatedHullAABB = b3AABB_Inflate( hullAABB, specDist );
	b3AABB queryBounds = computeVoxelBounds( voxelsA.data, inflatedHullAABB.lowerBound, inflatedHullAABB.upperBound );

	// refresh the voxel cache
	refreshVoxCache( context->contact, voxelsA.data, queryBounds );

	// early exit if no voxels were in the query bounds
	b3VoxelQueryCache* cache = &context->contact->queryCache;
	if ( cache->count == 0 )
		return;

	// hull points in voxel space
	b3Vec3* hullPoints = b3Bump( &arena, hullB->vertexCount * sizeof( b3Vec3 ) );
	// hull planes in hull space
	const b3Plane* hullPlanes = b3GetHullPlanes( hullB );
	// hull faces
	const b3HullFace* hullFaces = b3GetHullFaces( hullB );
	// hull edges
	const b3HullHalfEdge* hullEdges = b3GetHullEdges( hullB );

	{ // transform hull points to voxel space
		const b3Vec3* pts = b3GetHullPoints( hullB );
		for ( int i = 0; i < hullB->vertexCount; i++ )
		{
			hullPoints[i] = b3MulSV( invScale, transformPointMat( bToAMat, bToA.p, pts[i] ) );
		}
	}

	// cache hull incedent face indices for each voxel face normal direction
	int hullIncFaceIndices[6] = { -1, -1, -1, -1, -1, -1 };

	// cache voxel supports per hull face
	b3Vec3* voxSupportDirs = b3Bump( &arena, hullB->faceCount * sizeof( b3Vec3 ) );
	b3Vec3* voxSupportOffsets = b3Bump( &arena, hullB->faceCount * sizeof( b3Vec3 ) );
	float voxHalfExtent = 0.5f * voxelsA.scale;
	for ( int i = 0; i < hullB->faceCount; i++ )
	{
		voxSupportDirs[i] = b3Neg( b3MulMV( bToAMat, hullPlanes[i].normal ) );
		b3Vec3 corner = { copysignf( voxHalfExtent, voxSupportDirs[i].x ),
						  copysignf( voxHalfExtent, voxSupportDirs[i].y ),
						  copysignf( voxHalfExtent, voxSupportDirs[i].z ) };
		voxSupportOffsets[i] = b3MulMV( aToBMat, corner );
	}

	// cache edge separating axes
	b3Vec3* edgeOffsets = b3Bump( &arena, 3 * hullB->edgeCount / 2 * sizeof( b3Vec3 ) );
	b3Vec3* edgeDirs = b3Bump( &arena, 3 * hullB->edgeCount / 2 * sizeof( b3Vec3 ) );
	memset( edgeDirs, 0, 3 * hullB->edgeCount / 2 * sizeof( b3Vec3 ) );
	for ( int i = 0; i < hullB->edgeCount; i += 2 )
	{
		// this chunk of code is designed after b3ComputeSeparatingAxis in convex_manifold.c,
		// so we try to match the naming conventions used there.
		const b3HullHalfEdge* edge = hullEdges + i;
		const b3HullHalfEdge* twin = hullEdges + edge->twin;

		b3Vec3 DC = b3Neg( b3Sub( hullPoints[twin->origin], hullPoints[edge->origin] ) );
		b3Vec3 bC = b3Neg( b3MulMV( bToAMat, hullPlanes[edge->face].normal ) );
		b3Vec3 bD = b3Neg( b3MulMV( bToAMat, hullPlanes[twin->face].normal ) );

		for ( int axis = 0; axis < 3; axis++ )
		{
			// for our edges, there's a neat property we can take advantage of. Since we're operating in *voxel* space,
			// all face normals are aligned with the coordinate axes, and all edge directions are also aligned with
			// the coordinate axes. In addition, we're in voxel scale, which means that each edge direction is also a
			// unit vector, so all of the voxel vectors are vectors with a 1/-1 component, and two 0 components. Taking
			// the dot product of such a vector and another arbitrary vector, the 0s will cancel out, and the non-zero
			// axis will be 1 * b[axis], so the whole dot product reduces down to just extracting the relevant component
			// of the second vector. In addition, we reduce all 12 box edges down to just 3 unique directions aligned
			// with the coordinate axes.

			int altAxis0 = ( axis + 1 ) % 3;
			int altAxis1 = ( axis + 2 ) % 3;
			static const float EPS = -0.0001f;

			// our "dot products" of aDir . bFaceNormal
			float CBA = FLT( bC, axis );
			float DBA = FLT( bD, axis );

			// if the "dot products" have the same sign or are very close to zero, the edge is not a separating axis.
			// point the same direction = the edge cannot pass through both face planes
			// one or the other near zero = the edge is near parallel to one of the face planes
			if ( CBA * DBA >= EPS )
				continue;

			// check for near parallel edges (we don't need to scale the tolerance, since voxel edges are length 1)
			float maxCD = b3MaxFloat( fabsf( CBA ), fabsf( DBA ) );
			if ( maxCD <= B3_PARALLEL_EDGE_TOL )
				continue;

			// now we need to do the same, but in the opposite direction (bDir . aFaceNormal)
			// however, we don't yet know which of the four parallel cube edges we're going to choose yet.
			// So, while we know our face normals point along the other two coordinate axes, we don't know which
			// *direction* along those axes the faces point. However, this isn't a problem precisely *because*
			// we haven't selected a specific edge yet. We can still reject if bDir is near parallel to the cube's
			// face planes by checking if either "dot product" is near zero. In any *other* case, two of the four
			// edges will have face normals that point in the *same* direction relative to bDir, but by definition
			// that means the other two have normals that point in *opposite* directions. We don't need to "check"
			// for opposite signs, because we know that, if not parallel to a face, exactly two of the edges would
			// pass that check, so long as we choose one of those two edges. And we can do just that below.
			float ADC = FLT( DC, altAxis0 );
			float BDC = FLT( DC, altAxis1 );

			// if either is near zero, again the edge (all four of them) is near parallel to one of the face planes.
			if ( -fabsf( ADC * BDC ) >= EPS )
				continue;

			// now we can compute our normal vector/separating axis
			float t = -CBA / ( DBA - CBA );
			b3Vec3 normal = b3Normalize( b3Lerp( bC, bD, t ) );

			// finally, we select which edge to use based on the direction our normal, computed from
			// b's face normals, is pointing. Offset is one of the endpoints of the selected edge.
			b3Vec3 offset = { 0 };
			FLT( offset, axis ) = 0.5f;
			FLT( offset, altAxis0 ) = copysignf( 0.5f, FLT( normal, altAxis0 ) );
			FLT( offset, altAxis1 ) = copysignf( 0.5f, FLT( normal, altAxis1 ) );

			edgeOffsets[( i / 2 ) * 3 + axis] = offset;
			edgeDirs[( i / 2 ) * 3 + axis] = normal;
		}
	}

	// perform sat tests for voxels
	for ( int v = 0; v < cache->count; v++ )
	{
		uint32_t flags = cache->flags[v];
		b3Vec3 voxMin = { cache->vMinX[v], cache->vMinY[v], cache->vMinZ[v] };
		b3Vec3 voxCenter = b3Add( voxMin, b3Vec3Of( 0.5f ) );
		b3Vec3 cDir = b3Sub( hullCenter, voxCenter );

		// cull voxels that are only back faces relative to the hull center
		// (i.e., all exposed faces of the voxel are facing away from the hull)
		uint32_t dirMask = 0;
		dirMask |= cDir.x < 0 ? b3_negXNeighbor : b3_posXNeighbor;
		dirMask |= cDir.y < 0 ? b3_negYNeighbor : b3_posYNeighbor;
		dirMask |= cDir.z < 0 ? b3_negZNeighbor : b3_posZNeighbor;
		if ( ( flags & dirMask ) == dirMask )
			continue;

		b3Vec3 voxMax = b3Add( voxMin, b3Vec3Of( 1.0f ) );

		// voxel center in hull space
		b3Vec3 vcInB = transformPointMat( aToBMat, aToBVec, b3MulSV( voxelsA.scale, voxCenter ) );

		// test voxel face axes against hull, skip voxel if separated
		float bestSepA = -FLT_MAX;
		b3Vec3 bestNormalA = { 0 };
		int normalAxisA = -1;
		if ( voxFacesVsHullSAT( voxMin, voxMax, flags, hullAABB, specDist, &bestSepA, &bestNormalA, &normalAxisA ) )
			continue;

		if ( ( flags & b3_isFaceVoxel ) == b3_isFaceVoxel )
		{
			// face voxels have no edges or corners exposed, so we only care about penetration along face normals.
			// We don't care if there is edge or corner penetration, since the edges and corners of this voxel are
			// non-structural. This is safe, because a face voxel by definition has neighbor voxels, which will either
			// be penetrated by a hull vertex, or have an edge or corner that penetrates the hull. So, any voxel edge or
			// voxel corner penetration will be covered by a nearby voxel's structural features. This also avoids ghost
			// collisions on voxel boundaries. It could be argued that checking the other axes could allow for early
			// outs, but when we build the contacts for a face voxel, we only add hull vertices within the bounds of the
			// exposed face. Worst case is bounded by the number of vertices on the hull's incident face, and the checks
			// for each vertex are exclusively less-than operations. Compare that to checking all hull faces (AND
			// edges), which is by definition more numerous than the number of vertices of a single face, and involve
			// dot products, cross products, and other heavy math. Face voxels will typically be the most common type of
			// voxel, and we cache the incident face per normal direction to amortize the cost across voxels, so face
			// voxels are drastically cheaper than a full generic SAT test per voxel.

			// if there was no exposed face plane with penetration, exit early
			if ( normalAxisA == -1 )
				continue;

			int altAxis0 = ( normalAxisA + 1 ) % 3;
			int altAxis1 = ( normalAxisA + 2 ) % 3;

			// get or set cached incident face index for the voxel face normal direction
			int cacheKey = ( normalAxisA << 1 ) | ( FLT( bestNormalA, normalAxisA ) < 0 ? 1 : 0 );
			if ( hullIncFaceIndices[cacheKey] == -1 )
			{
				int soaVertexCountB = ( hullB->vertexCount + 3 ) & ~3;
				const float* vxB = b3GetHullSoaVertices( hullB );
				const float* vyB = vxB + soaVertexCountB;
				const float* vzB = vyB + soaVertexCountB;

				b3Vec3 cB = b3AABB_Center( hullB->aabb );
				b3Vec3 hB = b3AABB_Extents( hullB->aabb );

				b3Vec3 normalInB = b3MulMV( aToBMat, bestNormalA );
				b3Vec3 direction = b3Neg( normalInB );
				float biasB = b3Dot( direction, cB ) + 1.0625f * b3Dot( b3Abs( direction ), hB );
				int supportIndex = b3GetSupportWide( b3Neg( normalInB ), vxB, vyB, vzB, soaVertexCountB, biasB );
				hullIncFaceIndices[cacheKey] = b3FindIncidentFace( hullB, normalInB, supportIndex );
			}

			// prepare the local manifold
			b3LocalManifold* m = context->manifoldBuffer + context->manifoldCount;
			m->normal = bestNormalA;
			m->points = context->pointBuffer + context->pointCount;
			m->pointCount = 0;

			// iterate face vertices to find candidate contact points
			int incFaceIndex = hullIncFaceIndices[cacheKey];
			const b3HullFace* incFace = &hullFaces[incFaceIndex];
			int edgeIndex = incFace->edge;
			do
			{
				const b3HullHalfEdge* edge = &hullEdges[edgeIndex];
				edgeIndex = edge->next;

				b3Vec3 pt = hullPoints[edge->origin];
				if ( FLT( pt, altAxis0 ) < FLT( voxMin, altAxis0 ) || FLT( pt, altAxis0 ) >= FLT( voxMax, altAxis0 ) ||
					 FLT( pt, altAxis1 ) < FLT( voxMin, altAxis1 ) || FLT( pt, altAxis1 ) >= FLT( voxMax, altAxis1 ) )
				{
					continue;
				}

				if ( FLT( pt, normalAxisA ) < FLT( voxMin, normalAxisA ) - specDist ||
					 FLT( pt, normalAxisA ) > FLT( voxMax, normalAxisA ) + specDist )
				{
					continue;
				}

				float vh = FLT( pt, normalAxisA );
				float vv =
					FLT( bestNormalA, normalAxisA ) < 0 ? FLT( voxMin, normalAxisA ) : FLT( voxMax, normalAxisA );
				float sep = FLT( bestNormalA, normalAxisA ) < 0 ? vv - vh : vh - vv;
				FLT( pt, normalAxisA ) = ( vh + vv ) * 0.5f;

				// create a contact point for this hull vertex inside the voxel
				m->points[m->pointCount].point = b3MulSV( voxelsA.scale, pt );
				m->points[m->pointCount].separation = sep * voxelsA.scale;
				m->pointCount++;
				context->pointCount++;
			}
			while ( edgeIndex != incFace->edge );

			if ( m->pointCount > 0 )
				context->manifoldCount++;

			continue;
		}

		// check hull face normals against voxel vertices, skip voxel if separated
		float bestSepB = -FLT_MAX;
		int bestFaceIndexB = -1;
		if ( hullFacesVsVoxSAT( vcInB, voxSupportDirs, voxSupportOffsets, flags, hullPlanes, hullB->faceCount,
								&bestSepB, &bestFaceIndexB ) )
		{
			continue;
		}

		// check voxel edges against hull edges, skip voxel if separated
		float bestSepE = -FLT_MAX;
		int bestEdgeIndexB = -1;
		int bestAxisA = -1;
		if ( voxEdgesVsHullSAT( voxCenter, flags, hullEdges, hullB->edgeCount, edgeDirs, edgeOffsets, hullPoints,
								specDist, &bestSepE, &bestEdgeIndexB, &bestAxisA ) )
		{
			continue;
		}

		// scale bestSepB to be in same units as bestSepA
		bestSepB = bestSepB * voxelsA.scale;

		int preClipManifoldCount = context->manifoldCount;
		int preClipPointCount = context->pointCount;
		float clipSep = -FLT_MAX;
		if ( bestSepA > bestSepB )
		{
			// alternate axes for the current face normal
			int altAxis0 = ( normalAxisA + 1 ) % 3;
			int altAxis1 = ( normalAxisA + 2 ) % 3;

			bool canClipNegAxis0 = !( flags & axisNeighbors[altAxis0][0] );
			bool canClipPosAxis0 = !( flags & axisNeighbors[altAxis0][1] );
			bool canClipNegAxis1 = !( flags & axisNeighbors[altAxis1][0] );
			bool canClipPosAxis1 = !( flags & axisNeighbors[altAxis1][1] );

			// get or set cached incident face index for the voxel face normal direction
			int cacheKey = ( normalAxisA << 1 ) | ( FLT( bestNormalA, normalAxisA ) < 0 ? 1 : 0 );
			if ( hullIncFaceIndices[cacheKey] == -1 )
			{
				int soaVertexCountB = ( hullB->vertexCount + 3 ) & ~3;
				const float* vxB = b3GetHullSoaVertices( hullB );
				const float* vyB = vxB + soaVertexCountB;
				const float* vzB = vyB + soaVertexCountB;

				b3Vec3 cB = b3AABB_Center( hullB->aabb );
				b3Vec3 hB = b3AABB_Extents( hullB->aabb );

				b3Vec3 normalInB = b3MulMV( aToBMat, bestNormalA );
				b3Vec3 direction = b3Neg( normalInB );
				float biasB = b3Dot( direction, cB ) + 1.0625f * b3Dot( b3Abs( direction ), hB );
				int supportIndex = b3GetSupportWide( b3Neg( normalInB ), vxB, vyB, vzB, soaVertexCountB, biasB );
				hullIncFaceIndices[cacheKey] = b3FindIncidentFace( hullB, normalInB, supportIndex );
			}

			b3Vec3 polyBufferA[B3_MAX_CLIP_POINTS];
			b3Vec3 polyBufferB[B3_MAX_CLIP_POINTS];

			// build face polygon
			b3Vec3* srcPoly = polyBufferA;
			int srcPolyCount = 0;

			int incFaceIndex = hullIncFaceIndices[cacheKey];
			const b3HullFace* incFace = &hullFaces[incFaceIndex];

			int edgeIndex = incFace->edge;
			do
			{
				const b3HullHalfEdge* edge = &hullEdges[edgeIndex];
				srcPoly[srcPolyCount++] = hullPoints[edge->origin];
				edgeIndex = edge->next;
			}
			while ( edgeIndex != incFace->edge );

			b3Vec3* dstPoly = polyBufferB;
			int dstPolyCount = 0;

			{ // clip polygon against clippable axes
				if ( canClipNegAxis0 )
				{
					b3Vec3 p0 = srcPoly[srcPolyCount - 1];
					float sep0 = FLT( voxMin, altAxis0 ) - FLT( p0, altAxis0 );
					for ( int i = 0; i < srcPolyCount; i++ )
					{
						b3Vec3 p1 = srcPoly[i];
						float sep1 = FLT( voxMin, altAxis0 ) - FLT( p1, altAxis0 );
						if ( sep0 <= 0.0f && sep1 <= 0.0f )
						{
							// both points are inside the negative axis 0 clipping plane, keep the current point
							dstPoly[dstPolyCount++] = p1;
						}
						else if ( sep0 <= 0.0f && sep1 > 0.0f )
						{
							// edge goes from inside to outside, keep intersection point
							float t = sep0 / ( sep0 - sep1 );
							dstPoly[dstPolyCount++] = b3Lerp( p0, p1, t );
						}
						else if ( sep0 > 0.0f && sep1 <= 0.0f )
						{
							// edge goes from outside to inside, keep intersection and current point
							float t = sep0 / ( sep0 - sep1 );
							dstPoly[dstPolyCount++] = b3Lerp( p0, p1, t );
							dstPoly[dstPolyCount++] = p1;
						}

						p0 = p1;
						sep0 = sep1;
					}

					B3_SWAP( srcPoly, dstPoly );
					srcPolyCount = dstPolyCount;
					dstPolyCount = 0;
				}
				if ( canClipNegAxis1 )
				{
					b3Vec3 p0 = srcPoly[srcPolyCount - 1];
					float sep0 = FLT( voxMin, altAxis1 ) - FLT( p0, altAxis1 );
					for ( int i = 0; i < srcPolyCount; i++ )
					{
						b3Vec3 p1 = srcPoly[i];
						float sep1 = FLT( voxMin, altAxis1 ) - FLT( p1, altAxis1 );
						if ( sep0 <= 0.0f && sep1 <= 0.0f )
						{
							// both points are inside the negative axis 1 clipping plane, keep the current point
							dstPoly[dstPolyCount++] = p1;
						}
						else if ( sep0 <= 0.0f && sep1 > 0.0f )
						{
							// edge goes from inside to outside, keep intersection point
							float t = sep0 / ( sep0 - sep1 );
							dstPoly[dstPolyCount++] = b3Lerp( p0, p1, t );
						}
						else if ( sep0 > 0.0f && sep1 <= 0.0f )
						{
							// edge goes from outside to inside, keep intersection and current point
							float t = sep0 / ( sep0 - sep1 );
							dstPoly[dstPolyCount++] = b3Lerp( p0, p1, t );
							dstPoly[dstPolyCount++] = p1;
						}

						p0 = p1;
						sep0 = sep1;
					}

					B3_SWAP( srcPoly, dstPoly );
					srcPolyCount = dstPolyCount;
					dstPolyCount = 0;
				}
				if ( canClipPosAxis0 )
				{
					b3Vec3 p0 = srcPoly[srcPolyCount - 1];
					float sep0 = FLT( p0, altAxis0 ) - FLT( voxMax, altAxis0 );
					for ( int i = 0; i < srcPolyCount; i++ )
					{
						b3Vec3 p1 = srcPoly[i];
						float sep1 = FLT( p1, altAxis0 ) - FLT( voxMax, altAxis0 );
						if ( sep0 <= 0.0f && sep1 <= 0.0f )
						{
							// both points are inside the positive axis 0 clipping plane, keep the current point
							dstPoly[dstPolyCount++] = srcPoly[i];
						}
						else if ( sep0 <= 0.0f && sep1 > 0.0f )
						{
							// edge goes from inside to outside, keep intersection point
							float t = sep0 / ( sep0 - sep1 );
							dstPoly[dstPolyCount++] = b3Lerp( p0, p1, t );
						}
						else if ( sep0 > 0.0f && sep1 <= 0.0f )
						{
							// edge goes from outside to inside, keep intersection and current point
							float t = sep0 / ( sep0 - sep1 );
							dstPoly[dstPolyCount++] = b3Lerp( p0, p1, t );
							dstPoly[dstPolyCount++] = p1;
						}

						p0 = p1;
						sep0 = sep1;
					}

					B3_SWAP( srcPoly, dstPoly );
					srcPolyCount = dstPolyCount;
					dstPolyCount = 0;
				}
				if ( canClipPosAxis1 )
				{
					b3Vec3 p0 = srcPoly[srcPolyCount - 1];
					float sep0 = FLT( p0, altAxis1 ) - FLT( voxMax, altAxis1 );
					for ( int i = 0; i < srcPolyCount; i++ )
					{
						b3Vec3 p1 = srcPoly[i];
						float sep1 = FLT( p1, altAxis1 ) - FLT( voxMax, altAxis1 );
						if ( sep0 <= 0.0f && sep1 <= 0.0f )
						{
							// both points are inside the positive axis 1 clipping plane, keep the current point
							dstPoly[dstPolyCount++] = p1;
						}
						else if ( sep0 <= 0.0f && sep1 > 0.0f )
						{
							// edge goes from inside to outside, keep intersection point
							float t = sep0 / ( sep0 - sep1 );
							dstPoly[dstPolyCount++] = b3Lerp( p0, p1, t );
						}
						else if ( sep0 > 0.0f && sep1 <= 0.0f )
						{
							// edge goes from outside to inside, keep intersection and current point
							float t = sep0 / ( sep0 - sep1 );
							dstPoly[dstPolyCount++] = b3Lerp( p0, p1, t );
							dstPoly[dstPolyCount++] = p1;
						}

						p0 = p1;
						sep0 = sep1;
					}

					B3_SWAP( srcPoly, dstPoly );
					srcPolyCount = dstPolyCount;
					dstPolyCount = 0;
				}
			}
			{ // cull points outside of unclippable axes
				if ( !canClipNegAxis0 )
				{
					int j = 0;
					for ( int i = 0; i < srcPolyCount; i++ )
					{
						if ( FLT( srcPoly[i], altAxis0 ) >= FLT( voxMin, altAxis0 ) )
						{
							srcPoly[j++] = srcPoly[i];
						}
					}
					srcPolyCount = j;
				}
				if ( !canClipNegAxis1 )
				{
					int j = 0;
					for ( int i = 0; i < srcPolyCount; i++ )
					{
						if ( FLT( srcPoly[i], altAxis1 ) >= FLT( voxMin, altAxis1 ) )
						{
							srcPoly[j++] = srcPoly[i];
						}
					}
					srcPolyCount = j;
				}
				if ( !canClipPosAxis0 )
				{
					int j = 0;
					for ( int i = 0; i < srcPolyCount; i++ )
					{
						if ( FLT( srcPoly[i], altAxis0 ) < FLT( voxMax, altAxis0 ) )
						{
							srcPoly[j++] = srcPoly[i];
						}
					}
					srcPolyCount = j;
				}
				if ( !canClipPosAxis1 )
				{
					int j = 0;
					for ( int i = 0; i < srcPolyCount; i++ )
					{
						if ( FLT( srcPoly[i], altAxis1 ) < FLT( voxMax, altAxis1 ) )
						{
							srcPoly[j++] = srcPoly[i];
						}
					}
					srcPolyCount = j;
				}
			}

			// prepare the local manifold
			b3LocalManifold* m = context->manifoldBuffer + context->manifoldCount;
			m->normal = bestNormalA;
			m->points = context->pointBuffer + context->pointCount;
			m->pointCount = 0;

			// add contacts for each point that survived clipping
			for ( int i = 0; i < srcPolyCount; i++ )
			{
				b3Vec3 pt = srcPoly[i];
				float vh = FLT( pt, normalAxisA );
				float vv =
					FLT( bestNormalA, normalAxisA ) < 0 ? FLT( voxMin, normalAxisA ) : FLT( voxMax, normalAxisA );
				float sep = FLT( bestNormalA, normalAxisA ) < 0 ? vv - vh : vh - vv;
				FLT( pt, normalAxisA ) = ( vh + vv ) * 0.5f;

				// create a contact point for this vertex inside the voxel
				m->points[m->pointCount].point = b3MulSV( voxelsA.scale, pt );
				m->points[m->pointCount].separation = sep * voxelsA.scale;
				m->pointCount++;
				context->pointCount++;

				clipSep = b3MaxFloat( clipSep, m->points[m->pointCount].separation );
			}

			if ( m->pointCount > 0 )
				context->manifoldCount++;
		}
		else
		{
			const b3Vec3* hullpts = b3GetHullPoints( hullB );
			const b3HullFace* faceB = &hullFaces[bestFaceIndexB];
			const b3Plane* planeB = &hullPlanes[bestFaceIndexB];
			b3Vec3 dir = voxSupportDirs[bestFaceIndexB];
			b3Vec3 absDir = b3Abs( dir );

			// get incident face on voxel
			int normalAxis = absDir.x > absDir.y ? ( absDir.x > absDir.z ? 0 : 2 ) : ( absDir.y > absDir.z ? 1 : 2 );
			int altAxis0 = ( normalAxis + 1 ) % 3;
			int altAxis1 = ( normalAxis + 2 ) % 3;

			bool edgeCanCollide[5] = {
				!( flags & axisNeighbors[altAxis0][1] ),
				!( flags & axisNeighbors[altAxis1][0] ),
				!( flags & axisNeighbors[altAxis0][0] ),
				!( flags & axisNeighbors[altAxis1][1] ),
				true, // sentinel for edges created during clipping, which are not part of the original face
			};

			b3Vec3 normalOffset =
				b3MulSV( copysignf( voxHalfExtent, FLT( dir, normalAxis ) ), COLUMN( aToBMat, normalAxis ) );
			b3Vec3 altOffset0 = b3MulSV( voxHalfExtent, COLUMN( aToBMat, altAxis0 ) );
			b3Vec3 altOffset1 = b3MulSV( voxHalfExtent, COLUMN( aToBMat, altAxis1 ) );

			b3Vec3 polyBufferA[B3_MAX_CLIP_POINTS];
			b3Vec3 polyBufferB[B3_MAX_CLIP_POINTS];
			int edgeBufferA[B3_MAX_CLIP_POINTS];
			int edgeBufferB[B3_MAX_CLIP_POINTS];

			// create clip polygon for the incident face on the voxel
			b3Vec3 faceCenter = b3Add( vcInB, normalOffset );
			b3Vec3* srcPoly = polyBufferA;
			int* srcEdges = edgeBufferA;
			int srcPolyCount = 4;
			srcPoly[0] = b3Add( faceCenter, b3Add( altOffset0, altOffset1 ) );
			srcPoly[1] = b3Add( faceCenter, b3Add( altOffset0, b3Neg( altOffset1 ) ) );
			srcPoly[2] = b3Add( faceCenter, b3Add( b3Neg( altOffset0 ), b3Neg( altOffset1 ) ) );
			srcPoly[3] = b3Add( faceCenter, b3Add( b3Neg( altOffset0 ), altOffset1 ) );
			srcEdges[0] = 0;
			srcEdges[1] = 1;
			srcEdges[2] = 2;
			srcEdges[3] = 3;

			b3Vec3* dstPoly = polyBufferB;
			int* dstEdges = edgeBufferB;
			int dstPolyCount = 0;

			int edgeIndex = faceB->edge;
			do
			{
				// get clipping plane
				const b3HullHalfEdge* edge = hullEdges + edgeIndex;
				int nextEdgeIndex = edge->next;
				const b3HullHalfEdge* next = hullEdges + nextEdgeIndex;
				b3Vec3 vertex1 = hullpts[edge->origin];
				b3Vec3 vertex2 = hullpts[next->origin];
				b3Vec3 tangent = b3Normalize( b3Sub( vertex2, vertex1 ) );
				b3Vec3 binormal = b3Cross( tangent, planeB->normal );
				b3Plane clipPlane = b3MakePlaneFromNormalAndPoint( binormal, vertex1 );

				b3Vec3 p0 = srcPoly[srcPolyCount - 1];
				int e0 = srcEdges[srcPolyCount - 1];
				float sep0 = b3PlaneSeparation( clipPlane, p0 );
				for ( int i = 0; i < srcPolyCount; i++ )
				{
					b3Vec3 p1 = srcPoly[i];
					int e1 = srcEdges[i];

					float sep1 = b3PlaneSeparation( clipPlane, p1 );
					if ( sep0 <= 0.0f && sep1 <= 0.0f )
					{
						// both points are inside the clipping plane, keep the current point
						dstPoly[dstPolyCount] = p1;
						dstEdges[dstPolyCount] = e1;
						dstPolyCount++;
					}
					else if ( sep0 <= 0.0f && sep1 > 0.0f )
					{
						// edge goes from inside to outside, keep intersection point
						b3Vec3 intersection = b3Lerp( p0, p1, sep0 / ( sep0 - sep1 ) );
						dstPoly[dstPolyCount] = intersection;
						dstEdges[dstPolyCount] = 4; // dropping p1, so new edge
						dstPolyCount++;
					}
					else if ( sep0 > 0.0f && sep1 <= 0.0f )
					{
						// edge goes from outside to inside, keep intersection and current point
						b3Vec3 intersection = b3Lerp( p0, p1, sep0 / ( sep0 - sep1 ) );
						dstPoly[dstPolyCount] = intersection;
						dstEdges[dstPolyCount] = e0;
						dstPolyCount++;
						dstPoly[dstPolyCount] = p1;
						dstEdges[dstPolyCount] = e1;
						dstPolyCount++;
					}

					p0 = p1;
					e0 = e1;
					sep0 = sep1;
				}

				// swap buffers
				B3_SWAP( srcPoly, dstPoly );
				B3_SWAP( srcEdges, dstEdges );
				srcPolyCount = dstPolyCount;
				dstPolyCount = 0;

				edgeIndex = edge->next;
			}
			while ( edgeIndex != faceB->edge );

			// prepare the local manifold
			b3LocalManifold* m = context->manifoldBuffer + context->manifoldCount;
			m->normal = b3Neg( b3MulMV( bToAMat, planeB->normal ) );
			m->points = context->pointBuffer + context->pointCount;
			m->pointCount = 0;

			// add contacts for each point that survived clipping
			for ( int i = 0, j = srcPolyCount - 1; i < srcPolyCount; j = i, i++ )
			{
				// if the point lies along a non-structural edge, cull it
				int incomingEdge = srcEdges[j];
				int outgoingEdge = srcEdges[i];
				if ( !edgeCanCollide[incomingEdge] || !edgeCanCollide[outgoingEdge] )
					continue;

				b3Vec3 point = srcPoly[i];
				float sep = b3PlaneSeparation( *planeB, point );
				b3Vec3 pt = transformPointMat( bToAMat, bToA.p, point );

				m->points[m->pointCount].point = pt;
				m->points[m->pointCount].separation = sep;
				m->pointCount++;
				context->pointCount++;

				clipSep = b3MaxFloat( clipSep, m->points[m->pointCount].separation );
			}

			if ( m->pointCount > 0 )
				context->manifoldCount++;
		}

		// attempt edge contact if it is better.
		if ( bestEdgeIndexB != -1 && bestSepE * voxelsA.scale > clipSep + edgeTolerance )
		{
			const b3HullHalfEdge* edge = hullEdges + bestEdgeIndexB;
			const b3HullHalfEdge* twin = hullEdges + edge->twin;
			int axis = bestAxisA;
			b3Vec3 normal = edgeDirs[( bestEdgeIndexB / 2 ) * 3 + axis];

			b3Vec3 pt0B = hullPoints[edge->origin];
			b3Vec3 pt1B = hullPoints[twin->origin];
			b3Vec3 eB = b3Sub( pt1B, pt0B );

			b3Vec3 offset = edgeOffsets[( bestEdgeIndexB / 2 ) * 3 + axis];
			b3Vec3 pt0A = b3Add( voxCenter, offset );

			// flip the offset of the edge dir axis to get the opposite corner
			FLT( offset, axis ) = -FLT( offset, axis );
			b3Vec3 pt1A = b3Add( voxCenter, offset );
			b3Vec3 eA = b3Sub( pt1A, pt0A );

			// compute the closest points between the voxel edge and the hull edge
			b3SegmentDistanceResult result = b3LineDistance( pt0A, eA, pt0B, eB );
			if ( !b3IsWithinSegments( &result ) )
				continue;

			// overwrite any manifold with the better edge manifold
			context->manifoldCount = preClipManifoldCount;
			context->pointCount = preClipPointCount;
			float separation = b3Dot( normal, b3Sub( result.point2, result.point1 ) );
			b3Vec3 point = b3MulSV( 0.5f, b3Add( result.point1, result.point2 ) );

			b3LocalManifold* m = context->manifoldBuffer + context->manifoldCount++;
			m->normal = normal;
			m->points = context->pointBuffer + context->pointCount++;

			m->points[0].point = b3MulSV( voxelsA.scale, point );
			m->points[0].separation = separation * voxelsA.scale;

			m->pointCount = 1;
		}
	}
}

typedef struct IntersectNode
{
	const b3VoxelNode* node;
	uint32_t height;
	b3Uint3 pos;
} IntersectNode;

static void initVoxVoxContext( VoxCollideContext* context, VoxVoxContext* vv, b3Transform bToA, b3Arena* arena )
{
	vv->voxelsA = context->voxelsA.data;
	vv->voxelsB = context->voxelsB.data;
	vv->invScale = 1.0f / context->voxelsA.scale;
	vv->specDist = B3_SPECULATIVE_DISTANCE * vv->invScale;
	vv->bToAMat = b3MakeMatrixFromQuat( bToA.q );
	vv->bToAVec = b3MulSV( vv->invScale, bToA.p );
	vv->aToBMat = b3Transpose( vv->bToAMat );
	vv->aToBVec = b3MulMV( vv->aToBMat, b3Neg( vv->bToAVec ) );

	vv->extentsAInB[0] = b3MulMV( b3AbsMatrix3( vv->aToBMat ), b3Vec3Of( 0.5f ) );
	vv->extentsBInA[0] = b3MulMV( b3AbsMatrix3( vv->bToAMat ), b3Vec3Of( 0.5f ) );

	for ( uint32_t i = 1; i <= context->voxelsA.data->treeHeight + 1; ++i )
	{
		vv->extentsAInB[i] = b3MulSV( 4, vv->extentsAInB[i - 1] );
	}

	for ( uint32_t i = 1; i <= context->voxelsB.data->treeHeight + 1; ++i )
	{
		vv->extentsBInA[i] = b3MulSV( 4, vv->extentsBInA[i - 1] );
	}

	// note, we're using 256 as the buffer capacity for now. We'll have to see if that's big enough.
	// it might be better to use a single large pair buffer, and then arrays of indices for each type.

	vv->cornerAFaceBPairs.pairs = b3Bump( arena, 256 * sizeof( VoxelPair ) );
	vv->cornerAFaceBPairs.count = 0;

	vv->cornerBFaceAPairs.pairs = b3Bump( arena, 256 * sizeof( VoxelPair ) );
	vv->cornerBFaceAPairs.count = 0;

	vv->edgePairs.pairs = b3Bump( arena, 256 * sizeof( VoxelPair ) );
	vv->edgePairs.count = 0;

	vv->fullPairs.pairs = b3Bump( arena, 256 * sizeof( VoxelPair ) );
	vv->fullPairs.count = 0;
}

static void intersectLeaves( VoxVoxContext* context, IntersectNode nodeA, IntersectNode nodeB )
{
	// A lot of time is spent in this case, the overwhelming majority in fact.
	// Some thoughts for optimization:
	// - Precompute bounding boxes in opposing coordinate frames for all nodes/voxels. Avoids performing
	//   transformations and math per iteration, and avoids redundant computations when multiple recursive calls
	//   visit the same nodes and voxels. (I've tried this actually, and perhaps unsurprisingly it's far too
	//   expensive to precompute for *all* voxels. Perhaps if we could instead lazily compute on demand and cache
	//   the results it would be more effective. Only question is how to manage the cache, and how much branching to
	//   check the cache would interfere with performance gains.)
	// - Flatten the recursion into an explicit stack to reduce function call overhead.
	// - Split the masks so that we know which buffer to use without having to branch/lookup the buffer inside the inner
	// loop.
	// - Of course, finally, transform multiple voxels simultaneously with SIMD.

	// another idea I've had just recently is to separate the intersection logic into two phases. The first phase,
	// which we know is very fast, is to build a set of leaf node pairs, and not step into the voxels just yet. During
	// this phase, we can precompute data, like transformed voxel positions, once per unique leaf node. Then, finally,
	// the second phase is intersecting all of the leaf node pairs from the first phase, using the precomputed data for
	// the intersection tests, without having to recompute the transformed positions for each voxel potentially multiple
	// times.

	const b3VoxelNodeExt* extA = getVoxelNodeExt( context->voxelsA, nodeA.node );
	const b3VoxelNodeExt* extB = getVoxelNodeExt( context->voxelsB, nodeB.node );
	const b3VoxelAttrs* attrsA = b3GetVoxelAttrs( context->voxelsA );
	const b3VoxelAttrs* attrsB = b3GetVoxelAttrs( context->voxelsB );
	uint32_t childrenOffsetA = nodeA.node->childrenOffset;
	uint32_t childrenOffsetB = nodeB.node->childrenOffset;

	// 0 -> internal voxel, 1 -> corner voxel, 2 -> edge voxel, 3 -> face voxel
	VoxelPairBuffer* LUT[4][4] = {
		{ NULL, NULL, NULL, NULL },
		{ NULL, &context->fullPairs, &context->fullPairs, &context->cornerAFaceBPairs },
		{ NULL, &context->fullPairs, &context->fullPairs, NULL }, // TMP: for now, edge-edge pairs go through full pairs
		{ NULL, &context->cornerBFaceAPairs, NULL, NULL },
	};

	b3Vec3 nodeCenterA = { (float)nodeA.pos.x + 2.0f, (float)nodeA.pos.y + 2.0f, (float)nodeA.pos.z + 2.0f };
	b3Vec3 nodeCenterInB = transformPointMat( context->aToBMat, context->aToBVec, nodeCenterA );
	b3Vec3 nodeExtentsInB = context->extentsAInB[1];
	b3Vec3 nodeMinInB = b3Sub( b3Sub( nodeCenterInB, nodeExtentsInB ), b3Vec3Of( context->specDist ) );
	b3Vec3 nodeMaxInB = b3Add( b3Add( nodeCenterInB, nodeExtentsInB ), b3Vec3Of( context->specDist ) );
	b3AABB aabbInB = computeVoxelBounds( context->voxelsB, nodeMinInB, nodeMaxInB );

	b3Uint3 lowerInB = { (uint32_t)aabbInB.lowerBound.x, (uint32_t)aabbInB.lowerBound.y,
						 (uint32_t)aabbInB.lowerBound.z };
	b3Uint3 upperInB = { (uint32_t)aabbInB.upperBound.x - 1, (uint32_t)aabbInB.upperBound.y - 1,
						 (uint32_t)aabbInB.upperBound.z - 1 };

	// determine which types of voxels in B are relevant based on the type of voxels present in A
	uint64_t occuB = 0;
	if ( extA->corners != 0 )
		occuB = extB->corners | extB->edges | extB->faces;
	else if ( extA->edges != 0 )
		occuB = extB->corners | extB->edges;
	else if ( extA->faces != 0 )
		occuB = extB->corners;

	uint64_t occupancyB = filterOccupancy( occuB, nodeB.pos, lowerInB, upperInB, 0 );
	while ( occupancyB )
	{
		uint32_t bitIndexB = countr_zero_64( occupancyB );
		occupancyB &= occupancyB - 1;

		uint32_t childIndexB = popcount_64( nodeB.node->occupancy & ( ( 1ULL << bitIndexB ) - 1 ) );
		uint32_t indexB = ( childrenOffsetB / sizeof( b3VoxelAttrs ) ) + childIndexB;
		uint8_t flagsB = attrsB[indexB].flags;

		b3Vec3 vMinB = {
			(float)( nodeB.pos.x | ( ( bitIndexB >> 0 ) & 0x3 ) ),
			(float)( nodeB.pos.y | ( ( bitIndexB >> 2 ) & 0x3 ) ),
			(float)( nodeB.pos.z | ( ( bitIndexB >> 4 ) & 0x3 ) ),
		};
		b3Vec3 centerB = b3Add( vMinB, b3Vec3Of( 0.5f ) );
		b3Vec3 centerInA = transformPointMat( context->bToAMat, context->bToAVec, centerB );
		b3Vec3 extentsInA = context->extentsBInA[0];
		b3Vec3 minInA = b3Sub( b3Sub( centerInA, extentsInA ), b3Vec3Of( context->specDist ) );
		b3Vec3 maxInA = b3Add( b3Add( centerInA, extentsInA ), b3Vec3Of( context->specDist ) );
		b3AABB aabbInA = computeVoxelBounds( context->voxelsA, minInA, maxInA );

		b3Uint3 lowerInA = { (uint32_t)aabbInA.lowerBound.x, (uint32_t)aabbInA.lowerBound.y,
							 (uint32_t)aabbInA.lowerBound.z };
		b3Uint3 upperInA = { (uint32_t)aabbInA.upperBound.x - 1, (uint32_t)aabbInA.upperBound.y - 1,
							 (uint32_t)aabbInA.upperBound.z - 1 };

		// use type of voxel B to filter occupancy to only relevant voxel types in A
		uint64_t occuA = extA->corners;
		if ( ( flagsB & b3_voxTypeMask ) != b3_isFaceVoxel )
			occuA |= extA->edges;
		if ( ( flagsB & b3_voxTypeMask ) == b3_isCornerVoxel )
			occuA |= extA->faces;

		uint64_t occupancyA = filterOccupancy( occuA, nodeA.pos, lowerInA, upperInA, 0 );
		while ( occupancyA )
		{
			uint32_t bitIndexA = countr_zero_64( occupancyA );
			occupancyA &= occupancyA - 1;

			b3Vec3 vMinA = {
				(float)( nodeA.pos.x | ( ( bitIndexA >> 0 ) & 0x3 ) ),
				(float)( nodeA.pos.y | ( ( bitIndexA >> 2 ) & 0x3 ) ),
				(float)( nodeA.pos.z | ( ( bitIndexA >> 4 ) & 0x3 ) ),
			};
			b3Vec3 centerA = b3Add( vMinA, b3Vec3Of( 0.5f ) );
			b3Vec3 centerAInB = transformPointMat( context->aToBMat, context->aToBVec, centerA );
			b3Vec3 extentsInB = context->extentsAInB[0];
			b3Vec3 minInB = b3Sub( b3Sub( centerAInB, extentsInB ), b3Vec3Of( context->specDist ) );
			b3Vec3 maxInB = b3Add( b3Add( centerAInB, extentsInB ), b3Vec3Of( context->specDist ) );
			if ( minInB.x >= centerB.x + 0.5f || maxInB.x <= centerB.x - 0.5f || minInB.y >= centerB.y + 0.5f ||
				 maxInB.y <= centerB.y - 0.5f || minInB.z >= centerB.z + 0.5f || maxInB.z <= centerB.z - 0.5f )
				continue;

			uint32_t childIndexA = popcount_64( nodeA.node->occupancy & ( ( 1ULL << bitIndexA ) - 1 ) );
			uint32_t indexA = ( childrenOffsetA / sizeof( b3VoxelAttrs ) ) + childIndexA;
			uint8_t flagsA = attrsA[indexA].flags;

			VoxelPairBuffer* buffer = LUT[flagsA >> 6][flagsB >> 6];
			buffer->pairs[buffer->count].centerA = centerA;
			buffer->pairs[buffer->count].centerB = centerB;
			buffer->pairs[buffer->count].flagsA = flagsA;
			buffer->pairs[buffer->count].flagsB = flagsB;
			buffer->count++;
		}
	}
}

static void intersectNodes( VoxVoxContext* context, IntersectNode nodeA, IntersectNode nodeB )
{
	if ( nodeA.height == 0 && nodeB.height == 0 )
	{
		intersectLeaves( context, nodeA, nodeB );
	}
	else if ( nodeA.height >= nodeB.height )
	{
		// compute the bounding box of node B in space A
		float nodeHalfWidth = (float)( 1 << ( ( nodeB.height + 1 ) * 2 - 1 ) );
		b3Vec3 center = { nodeB.pos.x + nodeHalfWidth, nodeB.pos.y + nodeHalfWidth, nodeB.pos.z + nodeHalfWidth };
		b3Vec3 centerInA = transformPointMat( context->bToAMat, context->bToAVec, center );
		b3Vec3 extentsInA = context->extentsBInA[nodeB.height + 1];
		b3Vec3 minInA = b3Sub( b3Sub( centerInA, extentsInA ), b3Vec3Of( context->specDist ) );
		b3Vec3 maxInA = b3Add( b3Add( centerInA, extentsInA ), b3Vec3Of( context->specDist ) );
		b3AABB aabbInA = computeVoxelBounds( context->voxelsA, minInA, maxInA );
		if ( aabbInA.lowerBound.x >= aabbInA.upperBound.x || aabbInA.lowerBound.y >= aabbInA.upperBound.y ||
			 aabbInA.lowerBound.z >= aabbInA.upperBound.z )
			return;

		// filter the occupancy of nodeA and recurse into children
		b3Uint3 lower = { (uint32_t)aabbInA.lowerBound.x, (uint32_t)aabbInA.lowerBound.y,
						  (uint32_t)aabbInA.lowerBound.z };
		b3Uint3 upper = { (uint32_t)aabbInA.upperBound.x - 1, (uint32_t)aabbInA.upperBound.y - 1,
						  (uint32_t)aabbInA.upperBound.z - 1 };
		uint64_t filteredOccupancy = filterOccupancy( nodeA.node->occupancy, nodeA.pos, lower, upper, nodeA.height );
		while ( filteredOccupancy )
		{
			uint32_t bitIndex = countr_zero_64( filteredOccupancy );
			filteredOccupancy &= filteredOccupancy - 1;

			uint32_t childrenOffset = nodeA.node->childrenOffset;
			uint32_t childIndex = popcount_64( nodeA.node->occupancy & ( ( 1ULL << bitIndex ) - 1 ) );

			b3Uint3 pos = nodeA.pos;
			pos.x |= ( ( bitIndex >> 0 ) & 0x3 ) << ( nodeA.height * 2 );
			pos.y |= ( ( bitIndex >> 2 ) & 0x3 ) << ( nodeA.height * 2 );
			pos.z |= ( ( bitIndex >> 4 ) & 0x3 ) << ( nodeA.height * 2 );

			IntersectNode childNodeA = {
				.node = (const b3VoxelNode*)( (uint8_t*)context->voxelsA + context->voxelsA->nodeOffset +
											  childrenOffset + childIndex * sizeof( b3VoxelNode ) ),
				.height = nodeA.height - 1,
				.pos = pos,
			};

			intersectNodes( context, childNodeA, nodeB );
		}
	}
	else
	{
		// compute the bounding box of node A in space B
		float nodeHalfWidth = (float)( 1 << ( ( nodeA.height + 1 ) * 2 - 1 ) );
		b3Vec3 center = { nodeA.pos.x + nodeHalfWidth, nodeA.pos.y + nodeHalfWidth, nodeA.pos.z + nodeHalfWidth };
		b3Vec3 centerInB = transformPointMat( context->aToBMat, context->aToBVec, center );
		b3Vec3 extentsInB = context->extentsAInB[nodeA.height + 1];
		b3Vec3 minInB = b3Sub( b3Sub( centerInB, extentsInB ), b3Vec3Of( context->specDist ) );
		b3Vec3 maxInB = b3Add( b3Add( centerInB, extentsInB ), b3Vec3Of( context->specDist ) );
		b3AABB aabbInB = computeVoxelBounds( context->voxelsB, minInB, maxInB );
		if ( aabbInB.lowerBound.x >= aabbInB.upperBound.x || aabbInB.lowerBound.y >= aabbInB.upperBound.y ||
			 aabbInB.lowerBound.z >= aabbInB.upperBound.z )
			return;

		// filter the occupancy of nodeB and recurse into children
		b3Uint3 lower = { (uint32_t)aabbInB.lowerBound.x, (uint32_t)aabbInB.lowerBound.y,
						  (uint32_t)aabbInB.lowerBound.z };
		b3Uint3 upper = { (uint32_t)aabbInB.upperBound.x - 1, (uint32_t)aabbInB.upperBound.y - 1,
						  (uint32_t)aabbInB.upperBound.z - 1 };
		uint64_t filteredOccupancy = filterOccupancy( nodeB.node->occupancy, nodeB.pos, lower, upper, nodeB.height );
		while ( filteredOccupancy )
		{
			uint32_t bitIndex = countr_zero_64( filteredOccupancy );
			filteredOccupancy &= filteredOccupancy - 1;

			uint32_t childrenOffset = nodeB.node->childrenOffset;
			uint32_t childIndex = popcount_64( nodeB.node->occupancy & ( ( 1ULL << bitIndex ) - 1 ) );

			b3Uint3 pos = nodeB.pos;
			pos.x |= ( ( bitIndex >> 0 ) & 0x3 ) << ( nodeB.height * 2 );
			pos.y |= ( ( bitIndex >> 2 ) & 0x3 ) << ( nodeB.height * 2 );
			pos.z |= ( ( bitIndex >> 4 ) & 0x3 ) << ( nodeB.height * 2 );

			IntersectNode childNodeB = {
				.node = (const b3VoxelNode*)( (uint8_t*)context->voxelsB + context->voxelsB->nodeOffset +
											  childrenOffset + childIndex * sizeof( b3VoxelNode ) ),
				.height = nodeB.height - 1,
				.pos = pos,
			};

			intersectNodes( context, nodeA, childNodeB );
		}
	}
}

static void intersectVoxelTrees( VoxVoxContext* vv )
{
	const b3VoxelNode* rootNodeA = (const b3VoxelNode*)( (uint8_t*)vv->voxelsA + vv->voxelsA->nodeOffset );
	const b3VoxelNode* rootNodeB = (const b3VoxelNode*)( (uint8_t*)vv->voxelsB + vv->voxelsB->nodeOffset );
	IntersectNode rootA = { rootNodeA, vv->voxelsA->treeHeight, { 0, 0, 0 } };
	IntersectNode rootB = { rootNodeB, vv->voxelsB->treeHeight, { 0, 0, 0 } };
	intersectNodes( vv, rootA, rootB );
}

static inline bool voxVoxFaceSAT( b3Vec3 extents, b3Vec3 d, uint32_t flags, float specDist, float* bestSep,
								  int* bestAxis, int* bestSign )
{
	for ( int axis = 0; axis < 3; axis++ )
	{
		bool hasNegNeighbor = ( flags & axisNeighbors[axis][0] ) != 0;
		bool hasPosNeighbor = ( flags & axisNeighbors[axis][1] ) != 0;
		float negSep = -FLT( d, axis ) - ( FLT( extents, axis ) + 0.5f );
		float posSep = FLT( d, axis ) - ( FLT( extents, axis ) + 0.5f );
		float negTol = hasNegNeighbor ? 0.0f : specDist;
		float posTol = hasPosNeighbor ? 0.0f : specDist;
		if ( negSep > negTol || posSep >= posTol )
		{
			return true;
		}

		if ( negSep > *bestSep && !hasNegNeighbor )
		{
			*bestSep = negSep;
			*bestAxis = axis;
			*bestSign = 0;
		}
		if ( posSep > *bestSep && !hasPosNeighbor )
		{
			*bestSep = posSep;
			*bestAxis = axis;
			*bestSign = 1;
		}
	}

	return false;
}

typedef struct EdgePair
{
	int axisA;
	int axisB;
	b3Vec3 offsetA;
	b3Vec3 offsetB;
	b3Vec3 normal;
	float sep;
} EdgePair;

static inline bool voxVoxTestEdgePair( VoxVoxContext* vv, float edgeExts[3][3], b3Vec3 d, uint32_t flagsA,
									   uint32_t flagsB, int axisA, int axisB, EdgePair* bestEdgePair )
{
	// used to determine if two edges on the same voxel are close to the same distance
	// from the opposing voxel's edge, in which case we break ties using the voxel flags
	static const float edgeEpsilon = 0.005f;

	int altAxisA0 = ( axisA + 1 ) % 3;
	int altAxisA1 = ( axisA + 2 ) % 3;

	// test the edge axis for separation
	float dot = b3AbsFloat( FLT( d, altAxisA1 ) * FLT( COLUMN( vv->bToAMat, axisB ), altAxisA0 ) -
							FLT( d, altAxisA0 ) * FLT( COLUMN( vv->bToAMat, axisB ), altAxisA1 ) );

	// if the edges are nearly parallel, they cannot form a separating axis
	if ( dot <= edgeEpsilon )
		return false;

	float sep = dot - edgeExts[axisA][axisB];
	if ( sep > vv->specDist )
		return true;

	if ( sep > bestEdgePair->sep )
	{
		// reconstruct L
		b3Vec3 L = { 0 };
		FLT( L, altAxisA0 ) = -FLT( COLUMN( vv->bToAMat, axisB ), altAxisA1 );
		FLT( L, altAxisA1 ) = FLT( COLUMN( vv->bToAMat, axisB ), altAxisA0 );

		// compute the contact normal, pointing from A to B
		b3Vec3 normal = b3Normalize( L );
		if ( b3Dot( normal, d ) < 0.0f )
			normal = b3Neg( normal );

		// form offsetA in local space
		float altA0 = b3AbsFloat( FLT( normal, altAxisA0 ) ) > edgeEpsilon
						  ? ( FLT( normal, altAxisA0 ) >= 0.0f ? 0.5f : -0.5f )
						  : ( flagsA & ( 1 << altAxisA0 ) ? -0.5f : 0.5f );
		float altA1 = b3AbsFloat( FLT( normal, altAxisA1 ) ) > edgeEpsilon
						  ? ( FLT( normal, altAxisA1 ) >= 0.0f ? 0.5f : -0.5f )
						  : ( flagsA & ( 1 << altAxisA1 ) ? -0.5f : 0.5f );

		// check that the selected edge is a structural edge
		uint32_t edgeNeighborsA = axisNeighbors[altAxisA0][altA0 >= 0.0f] | axisNeighbors[altAxisA1][altA1 >= 0.0f];
		if ( ( flagsA & edgeNeighborsA ) != 0 )
			return false;

		// form offsetB in local space
		int altAxisB0 = ( axisB + 1 ) % 3;
		int altAxisB1 = ( axisB + 2 ) % 3;

		b3Vec3 negNormal = b3Neg( b3MulMV( vv->aToBMat, normal ) );

		float altB0 = b3AbsFloat( FLT( negNormal, altAxisB0 ) ) > edgeEpsilon
						  ? ( FLT( negNormal, altAxisB0 ) >= 0.0f ? 0.5f : -0.5f )
						  : ( flagsB & ( 1 << altAxisB0 ) ? -0.5f : 0.5f );
		float altB1 = b3AbsFloat( FLT( negNormal, altAxisB1 ) ) > edgeEpsilon
						  ? ( FLT( negNormal, altAxisB1 ) >= 0.0f ? 0.5f : -0.5f )
						  : ( flagsB & ( 1 << altAxisB1 ) ? -0.5f : 0.5f );

		// check that the selected edge is a structural edge
		uint32_t edgeNeighborsB = axisNeighbors[altAxisB0][altB0 >= 0.0f] | axisNeighbors[altAxisB1][altB1 >= 0.0f];
		if ( ( flagsB & edgeNeighborsB ) != 0 )
			return false;

		b3Vec3 offsetA = { 0 };
		FLT( offsetA, altAxisA0 ) = altA0;
		FLT( offsetA, altAxisA1 ) = altA1;
		FLT( offsetA, axisA ) = -0.5;

		b3Vec3 offsetB = { 0 };
		FLT( offsetB, altAxisB0 ) = altB0;
		FLT( offsetB, altAxisB1 ) = altB1;
		FLT( offsetB, axisB ) = -0.5;

		// transform offsetB to A's local space
		offsetB = b3MulMV( vv->bToAMat, offsetB );

		bestEdgePair->axisA = axisA;
		bestEdgePair->axisB = axisB;
		bestEdgePair->offsetA = offsetA;
		bestEdgePair->offsetB = offsetB;
		bestEdgePair->normal = normal;
		bestEdgePair->sep = sep;
	}

	return false;
}

static inline bool voxVoxEdgeSAT( VoxVoxContext* vv, float edgeExts[3][3], b3Vec3 d, uint32_t flagsA, uint32_t flagsB,
								  EdgePair* bestEdgePair )
{
	for ( int axisA = 0; axisA < 3; axisA++ )
	{
		for ( int axisB = 0; axisB < 3; axisB++ )
		{
			if ( voxVoxTestEdgePair( vv, edgeExts, d, flagsA, flagsB, axisA, axisB, bestEdgePair ) )
				return true;
		}
	}

	return false;
}

static inline int voxVoxClipPoly( b3Vec3 refCenter, int refAxis, uint32_t refFlags, b3Vec3 incCenter, uint32_t incFlags,
								  b3Matrix3 incToRefMat, b3Vec3 supportDir, b3Vec3* outPoints )
{
	b3Vec3 absDir = b3Abs( supportDir );

	// incident axis is the axis with the largest component in supportDir
	int incAxis = ( absDir.x > absDir.y ) ? ( absDir.x > absDir.z ? 0 : 2 ) : ( absDir.y > absDir.z ? 1 : 2 );

	// incident sign is the sign of the support direction along the incident axis
	int incSign = FLT( supportDir, incAxis ) < 0.0f ? 0 : 1;

	// skip if the incident face is blocked by a neighboring voxel
	if ( ( incFlags & axisNeighbors[incAxis][incSign] ) != 0 )
		return 0;

	// alternate axes for the reference
	int refAltAxis0 = ( refAxis + 1 ) % 3;
	int refAltAxis1 = ( refAxis + 2 ) % 3;

	// get lists of clipping and non-clipping axes for the reference face
	int clippingAxes[4][2];
	int nonClippingAxes[4][2];
	int clippingCount = 0;
	int nonClippingCount = 0;

	for ( int i = 0; i < 2; i++ )
	{
		int axis = ( i == 0 ) ? refAltAxis0 : refAltAxis1;
		for ( int j = 0; j < 2; j++ )
		{
			if ( ( refFlags & axisNeighbors[axis][j] ) == 0 )
			{
				clippingAxes[clippingCount][0] = axis;
				clippingAxes[clippingCount][1] = j;
				clippingCount++;
			}
			else
			{
				nonClippingAxes[nonClippingCount][0] = axis;
				nonClippingAxes[nonClippingCount][1] = j;
				nonClippingCount++;
			}
		}
	}

	// alternate axes for the incident face
	int incAltAxis0 = ( incAxis + 1 ) % 3;
	int incAltAxis1 = ( incAxis + 2 ) % 3;

	// determine which edges of the incident face can potentially collide based on neighboring voxels
	bool edgeCanCollide[5] = {
		!( incFlags & axisNeighbors[incAltAxis0][1] ),
		!( incFlags & axisNeighbors[incAltAxis1][0] ),
		!( incFlags & axisNeighbors[incAltAxis0][0] ),
		!( incFlags & axisNeighbors[incAltAxis1][1] ),
		true, // sentinel for edges created during clipping, which are not part of the original face
	};

	// get the offsets for the incident face on B
	b3Vec3 normalOffset = b3MulSV( copysignf( 0.5f, FLT( supportDir, incAxis ) ), COLUMN( incToRefMat, incAxis ) );
	b3Vec3 altOffset0 = b3MulSV( 0.5f, COLUMN( incToRefMat, incAltAxis0 ) );
	b3Vec3 altOffset1 = b3MulSV( 0.5f, COLUMN( incToRefMat, incAltAxis1 ) );

	// initialize polygon and edge buffers for clipping
	b3Vec3 polyBufferA[B3_MAX_CLIP_POINTS];
	b3Vec3 polyBufferB[B3_MAX_CLIP_POINTS];
	int edgeBufferA[B3_MAX_CLIP_POINTS];
	int edgeBufferB[B3_MAX_CLIP_POINTS];

	b3Vec3 faceCenter = b3Add( incCenter, normalOffset );
	b3Vec3* srcPoly = polyBufferA;
	int* srcEdges = edgeBufferA;
	int srcPolyCount = 4;
	srcPoly[0] = b3Add( faceCenter, b3Add( altOffset0, altOffset1 ) );
	srcPoly[1] = b3Add( faceCenter, b3Add( altOffset0, b3Neg( altOffset1 ) ) );
	srcPoly[2] = b3Add( faceCenter, b3Add( b3Neg( altOffset0 ), b3Neg( altOffset1 ) ) );
	srcPoly[3] = b3Add( faceCenter, b3Add( b3Neg( altOffset0 ), altOffset1 ) );
	srcEdges[0] = 0;
	srcEdges[1] = 1;
	srcEdges[2] = 2;
	srcEdges[3] = 3;

	// perform clipping against the reference face
	b3Vec3* dstPoly = polyBufferB;
	int* dstEdges = edgeBufferB;
	int dstPolyCount = 0;
	for ( int i = 0; i < clippingCount; i++ )
	{
		int axis = clippingAxes[i][0];
		int sign = clippingAxes[i][1];

		float edge = FLT( refCenter, axis ) + ( sign == 1 ? 0.5f : -0.5f );

		b3Vec3 p0 = srcPoly[srcPolyCount - 1];
		int e0 = srcEdges[srcPolyCount - 1];
		float sep0 = sign == 1 ? FLT( p0, axis ) - edge : edge - FLT( p0, axis );
		bool in0 = sign == 1 ? sep0 < 0.0f : sep0 <= 0.0f;
		for ( int j = 0; j < srcPolyCount; j++ )
		{
			b3Vec3 p1 = srcPoly[j];
			int e1 = srcEdges[j];
			float sep1 = sign == 1 ? FLT( p1, axis ) - edge : edge - FLT( p1, axis );
			bool in1 = sign == 1 ? sep1 < 0.0f : sep1 <= 0.0f;
			if ( in0 && in1 )
			{
				// both points are inside the clipping plane, keep the current point
				dstPoly[dstPolyCount] = p1;
				dstEdges[dstPolyCount++] = e1;
			}
			else if ( in0 && !in1 )
			{
				// edge goes from inside to outside, keep intersection point
				float t = sep0 / ( sep0 - sep1 );
				dstPoly[dstPolyCount] = b3Lerp( p0, p1, t );
				dstEdges[dstPolyCount++] = 4;
			}
			else if ( !in0 && in1 )
			{
				// edge goes from outside to inside, keep intersection and current point
				float t = sep0 / ( sep0 - sep1 );
				dstPoly[dstPolyCount] = b3Lerp( p0, p1, t );
				dstEdges[dstPolyCount++] = e0;
				dstPoly[dstPolyCount] = p1;
				dstEdges[dstPolyCount++] = e1;
			}

			p0 = p1;
			e0 = e1;
			sep0 = sep1;
			in0 = in1;
		}

		B3_SWAP( srcPoly, dstPoly );
		B3_SWAP( srcEdges, dstEdges );
		srcPolyCount = dstPolyCount;
		dstPolyCount = 0;
	}

	// cull points outside the non-clipping axes
	bool cull[B3_MAX_CLIP_POINTS] = { 0 };
	for ( int i = 0; i < nonClippingCount; i++ )
	{
		int axis = nonClippingAxes[i][0];
		int sign = nonClippingAxes[i][1];
		float edge = FLT( refCenter, axis ) + ( sign == 1 ? 0.5f : -0.5f );

		for ( int j = 0; j < srcPolyCount; j++ )
		{
			float p = FLT( srcPoly[j], axis );
			float sep = sign == 1 ? p - edge : edge - p;
			bool in = sign == 1 ? sep < 0.0f : sep <= 0.0f;
			cull[j] = cull[j] || !in;
		}
	}

	// return points that survived clipping
	int outCount = 0;
	for ( int i = 0, j = srcPolyCount - 1; i < srcPolyCount; j = i, i++ )
	{
		// if the point lies along a non-structural edge, cull it
		int incomingEdge = srcEdges[j];
		int outgoingEdge = srcEdges[i];
		if ( !edgeCanCollide[incomingEdge] || !edgeCanCollide[outgoingEdge] || cull[i] )
			continue;

		outPoints[outCount++] = srcPoly[i];
	}

	return outCount;
}

static void collideVoxVox( VoxCollideContext* context, b3Transform bToA, b3Arena arena, float* isectMs, float* collMs )
{
	// While supporting voxel collisions between shapes of varying scales is an interesting
	// possibility, I feel that in practice varying voxel scales within the same game is unlikely to
	// be useful. There are useful assumptions we can make if we know the voxels are the same size,
	// so there's not much use in paying the extra complexity and performance cost of handling
	// varying voxel scales if we don't need to.
	B3_ASSERT( context->voxelsA.scale == context->voxelsB.scale );

	uint64_t ticks = b3GetTicks();

	// Intersect the voxel trees to find potential collision pairs
	// This performs overlap tests in both spaces, so all voxel pairs that result have
	// passed the 6 face normal SAT tests.
	VoxVoxContext vv;
	initVoxVoxContext( context, &vv, bToA, &arena );
	intersectVoxelTrees( &vv );

	// profiling shows isect is the most expensive part of vox-vox, by a factor of 10.
	// This is the most important thing to optimize or find a way to reuse work from frame to frame.
	*isectMs = b3GetMilliseconds( ticks );

	// precompute SAT data for voxels

	static uint8_t axisMasks[] = { b3_voxXsMask, b3_voxYsMask, b3_voxZsMask };

	// support directions for B's faces in A space, per face of B
	b3Vec3 supportDirsBInA[3][2];
	// support directions for A's faces in B space, per face of A
	b3Vec3 supportDirsAInB[3][2];

	// edge extents along separation axes for SAT tests between voxel edges
	float edgeExts[3][3] = { 0 };

	float edgeTolerance = B3_LINEAR_SLOP * vv.invScale;

	{ // precompute support directions for B's faces in A space
		// -x, +x, -y, +y, -z, +z
		for ( int i = 0; i < 3; i++ )
		{
			for ( int j = 0; j < 2; j++ )
			{
				b3Vec3 normal = { 0.0f, 0.0f, 0.0f };
				FLT( normal, i ) = ( j == 0 ) ? -1.0f : 1.0f;
				supportDirsBInA[i][j] = b3Neg( b3MulMV( vv.bToAMat, normal ) );
			}
		}
	}
	{ // precompute support directions for A's faces in B space
		// -x, +x, -y, +y, -z, +z
		for ( int i = 0; i < 3; i++ )
		{
			for ( int j = 0; j < 2; j++ )
			{
				b3Vec3 normal = { 0.0f, 0.0f, 0.0f };
				FLT( normal, i ) = ( j == 0 ) ? -1.0f : 1.0f;
				supportDirsAInB[i][j] = b3Neg( b3MulMV( vv.aToBMat, normal ) );
			}
		}
	}
	{ // precompute sum of extents along edge separating axes
		// Real-Time Collision Detection, section 4.4.1, Christer Ericson
		// All voxels have half extents of 0.5, so we can factor that out and multiply by 0.5 at the end,
		// saving 3 multiplications per edge extent calculation.
		b3Matrix3 absB2A = b3AbsMatrix3( vv.bToAMat );
		edgeExts[0][0] = ( absB2A.cx.y + absB2A.cx.z + absB2A.cy.x + absB2A.cz.x ) * 0.5f;
		edgeExts[0][1] = ( absB2A.cy.y + absB2A.cy.z + absB2A.cx.x + absB2A.cz.x ) * 0.5f;
		edgeExts[0][2] = ( absB2A.cz.y + absB2A.cz.z + absB2A.cx.x + absB2A.cy.x ) * 0.5f;
		edgeExts[1][0] = ( absB2A.cx.x + absB2A.cx.z + absB2A.cy.y + absB2A.cz.y ) * 0.5f;
		edgeExts[1][1] = ( absB2A.cy.x + absB2A.cy.z + absB2A.cx.y + absB2A.cz.y ) * 0.5f;
		edgeExts[1][2] = ( absB2A.cz.x + absB2A.cz.z + absB2A.cx.y + absB2A.cy.y ) * 0.5f;
		edgeExts[2][0] = ( absB2A.cx.x + absB2A.cx.y + absB2A.cy.z + absB2A.cz.z ) * 0.5f;
		edgeExts[2][1] = ( absB2A.cy.x + absB2A.cy.y + absB2A.cx.z + absB2A.cz.z ) * 0.5f;
		edgeExts[2][2] = ( absB2A.cz.x + absB2A.cz.y + absB2A.cx.z + absB2A.cy.z ) * 0.5f;
	}

	for ( int v = 0; v < vv.cornerAFaceBPairs.count; v++ )
	{
		b3Vec3 centerA = vv.cornerAFaceBPairs.pairs[v].centerA;
		b3Vec3 centerB = vv.cornerAFaceBPairs.pairs[v].centerB;
		centerA = transformPointMat( vv.aToBMat, vv.aToBVec, centerA );
		uint8_t flagsA = vv.cornerAFaceBPairs.pairs[v].flagsA;
		uint8_t flagsB = vv.cornerAFaceBPairs.pairs[v].flagsB;

		// determine the reference face on B using the flags and centers
		b3Vec3 d = b3Sub( centerA, centerB );

		int refAxis = ( flagsB & b3_voxXsMask ) != b3_voxXsMask ? 0 : ( flagsB & b3_voxYsMask ) != b3_voxYsMask ? 1 : 2;

		uint8_t axisMask = axisMasks[refAxis];
		int refSign = ( flagsB & axisMask ) == 0 ? FLT( d, refAxis ) > 0.0f : ( flagsB & axisMask ) > 4;

		b3Vec3 supportDir = supportDirsBInA[refAxis][refSign];
		b3Vec3 absDir = b3Abs( supportDir );

		int incAxis = ( absDir.x > absDir.y ) ? ( absDir.x > absDir.z ? 0 : 2 ) : ( absDir.y > absDir.z ? 1 : 2 );
		int incSignIndex = FLT( supportDir, incAxis ) < 0.0f ? 0 : 1;

		if ( ( flagsA & axisNeighbors[incAxis][incSignIndex] ) != 0 )
			continue;

		b3Vec3 normal = { 0 };
		FLT( normal, refAxis ) = ( refSign == 0 ) ? -1.0f : 1.0f;

		// prepare the local manifold
		b3LocalManifold* m = context->manifoldBuffer + context->manifoldCount;
		m->normal = b3Neg( b3MulMV( vv.bToAMat, normal ) );
		m->points = context->pointBuffer + context->pointCount;
		m->pointCount = 0;

		int refAltAxis0 = ( refAxis + 1 ) % 3;
		int refAltAxis1 = ( refAxis + 2 ) % 3;
		int incAltAxis0 = ( incAxis + 1 ) % 3;
		int incAltAxis1 = ( incAxis + 2 ) % 3;
		b3Vec3 refFaceCenter = b3Add( centerB, b3MulSV( 0.5f, normal ) );
		b3Vec3 incFaceCenter =
			b3Add( centerA, b3MulSV( ( incSignIndex == 0 ? -0.5f : 0.5f ), COLUMN( vv.aToBMat, incAxis ) ) );

		for ( int i = -1; i <= 1; i += 2 )
		{
			if ( ( flagsA & axisNeighbors[incAltAxis0][i == -1 ? 0 : 1] ) != 0 )
				continue;

			b3Vec3 incSide = b3Add( incFaceCenter, b3MulSV( 0.5f * i, COLUMN( vv.aToBMat, incAltAxis0 ) ) );
			for ( int j = -1; j <= 1; j += 2 )
			{
				if ( ( flagsA & axisNeighbors[incAltAxis1][j == -1 ? 0 : 1] ) != 0 )
					continue;

				b3Vec3 corner = b3Add( incSide, b3MulSV( 0.5f * j, COLUMN( vv.aToBMat, incAltAxis1 ) ) );

				if ( FLT( corner, refAltAxis0 ) < FLT( centerB, refAltAxis0 ) - 0.5f ||
					 FLT( corner, refAltAxis0 ) >= FLT( centerB, refAltAxis0 ) + 0.5f ||
					 FLT( corner, refAltAxis1 ) < FLT( centerB, refAltAxis1 ) - 0.5f ||
					 FLT( corner, refAltAxis1 ) >= FLT( centerB, refAltAxis1 ) + 0.5f )
					continue;

				float sep = refSign == 0 ? FLT( refFaceCenter, refAxis ) - FLT( corner, refAxis )
										 : FLT( corner, refAxis ) - FLT( refFaceCenter, refAxis );

				if ( sep > vv.specDist )
					continue;

				b3Vec3 pt = corner;
				FLT( pt, refAxis ) = ( FLT( pt, refAxis ) + FLT( refFaceCenter, refAxis ) ) * 0.5f;

				// add the corner as a contact point
				m->points[m->pointCount].point =
					b3MulSV( context->voxelsA.scale, transformPointMat( vv.bToAMat, vv.bToAVec, pt ) );
				m->points[m->pointCount].separation = sep * context->voxelsA.scale;
				m->pointCount++;
				context->pointCount++;
			}
		}

		if ( m->pointCount > 0 )
			context->manifoldCount++;
	}

	for ( int v = 0; v < vv.cornerBFaceAPairs.count; v++ )
	{
		b3Vec3 centerA = vv.cornerBFaceAPairs.pairs[v].centerA;
		b3Vec3 centerB = vv.cornerBFaceAPairs.pairs[v].centerB;
		centerB = transformPointMat( vv.bToAMat, vv.bToAVec, centerB );
		uint8_t flagsA = vv.cornerBFaceAPairs.pairs[v].flagsA;
		uint8_t flagsB = vv.cornerBFaceAPairs.pairs[v].flagsB;

		// determine the reference face on A using the flags and centers
		b3Vec3 d = b3Sub( centerB, centerA );

		// face voxels only have one axis with exposed faces, find which axis is not enclosed
		int refAxis = ( flagsA & b3_voxXsMask ) != b3_voxXsMask ? 0 : ( flagsA & b3_voxYsMask ) != b3_voxYsMask ? 1 : 2;

		// face voxels might have both sides exposed. If so, pick the side pointing towards the other voxel.
		// If not, pick the side that is exposed according to the flags.
		uint8_t axisMask = axisMasks[refAxis];
		int refSign = ( flagsA & axisMask ) == 0 ? FLT( d, refAxis ) > 0.0f : ( flagsA & axisMask ) > 4;

		// get the incident face on B using the reference face
		b3Vec3 supportDir = supportDirsAInB[refAxis][refSign];
		b3Vec3 absDir = b3Abs( supportDir );

		// incident axis is the axis with the largest component in supportDir
		int incAxis = ( absDir.x > absDir.y ) ? ( absDir.x > absDir.z ? 0 : 2 ) : ( absDir.y > absDir.z ? 1 : 2 );

		// incident sign is the sign of the support direction along the incident axis
		int incSign = FLT( supportDir, incAxis ) < 0.0f ? 0 : 1;

		// skip if the incident face is blocked by a neighboring voxel
		if ( ( flagsB & axisNeighbors[incAxis][incSign] ) != 0 )
			continue;

		b3Vec3 normal = { 0 };
		FLT( normal, refAxis ) = ( refSign == 0 ) ? -1.0f : 1.0f;

		// prepare the local manifold
		b3LocalManifold* m = context->manifoldBuffer + context->manifoldCount;
		m->normal = normal;
		m->points = context->pointBuffer + context->pointCount;
		m->pointCount = 0;

		// for each corner of the incident face, cull if nonstructural or outside the reference face
		// create contact points for the remaining valid corners
		int refAltAxis0 = ( refAxis + 1 ) % 3;
		int refAltAxis1 = ( refAxis + 2 ) % 3;
		int incAltAxis0 = ( incAxis + 1 ) % 3;
		int incAltAxis1 = ( incAxis + 2 ) % 3;
		b3Vec3 refFaceCenter = b3Add( centerA, b3MulSV( 0.5f, normal ) );
		b3Vec3 incFaceCenter =
			b3Add( centerB, b3MulSV( ( incSign == 0 ? -0.5f : 0.5f ), COLUMN( vv.bToAMat, incAxis ) ) );

		for ( int i = -1; i <= 1; i += 2 )
		{
			if ( ( flagsB & axisNeighbors[incAltAxis0][i == -1 ? 0 : 1] ) != 0 )
				continue;

			b3Vec3 incSide = b3Add( incFaceCenter, b3MulSV( 0.5f * i, COLUMN( vv.bToAMat, incAltAxis0 ) ) );
			for ( int j = -1; j <= 1; j += 2 )
			{
				if ( ( flagsB & axisNeighbors[incAltAxis1][j == -1 ? 0 : 1] ) != 0 )
					continue;

				b3Vec3 corner = b3Add( incSide, b3MulSV( 0.5f * j, COLUMN( vv.bToAMat, incAltAxis1 ) ) );

				if ( FLT( corner, refAltAxis0 ) < FLT( centerA, refAltAxis0 ) - 0.5f ||
					 FLT( corner, refAltAxis0 ) >= FLT( centerA, refAltAxis0 ) + 0.5f ||
					 FLT( corner, refAltAxis1 ) < FLT( centerA, refAltAxis1 ) - 0.5f ||
					 FLT( corner, refAltAxis1 ) >= FLT( centerA, refAltAxis1 ) + 0.5f )
					continue;

				float sep = refSign == 0 ? FLT( refFaceCenter, refAxis ) - FLT( corner, refAxis )
										 : FLT( corner, refAxis ) - FLT( refFaceCenter, refAxis );

				if ( sep > vv.specDist )
					continue;

				b3Vec3 pt = corner;
				FLT( pt, refAxis ) = ( FLT( pt, refAxis ) + FLT( refFaceCenter, refAxis ) ) * 0.5f;

				// add the corner as a contact point
				m->points[m->pointCount].point = b3MulSV( context->voxelsA.scale, pt );
				m->points[m->pointCount].separation = sep * context->voxelsA.scale;
				m->pointCount++;
				context->pointCount++;
			}
		}

		if ( m->pointCount > 0 )
			context->manifoldCount++;
	}

	for ( int v = 0; v < vv.edgePairs.count; v++ )
	{
		// This logic is currently considered broken. When two edges of the same voxel
		// are at the same penetration depth with respect to the separating axis, it is
		// insufficient to simply pick one over the other. Doing so leads to jitter as
		// the winning edge will flip between the two edges, since the correcting force
		// will result in more of a torque than a translational correction, leading to
		// the winning edge alternating and the overlap distance never fully resolving.
		// For the time being, we instead treat edge-edge pairs as full pairs for now.
		// This is theoretically more expensive, as it results in more tests and full
		// sutherland-hodgman clipping, but it does guarantee the correct contact points.
		// In theory there would be a way to fix this case to better handle the ambiguity,
		// and restore faster edge-edge pair case.

		b3Vec3 centerA = vv.edgePairs.pairs[v].centerA;
		b3Vec3 centerB = vv.edgePairs.pairs[v].centerB;
		b3Vec3 centerBInA = transformPointMat( vv.bToAMat, vv.bToAVec, centerB );
		uint8_t flagsA = vv.edgePairs.pairs[v].flagsA;
		uint8_t flagsB = vv.edgePairs.pairs[v].flagsB;

		b3Vec3 d = b3Sub( centerBInA, centerA );
		int axisA = countr_zero_32( flagsA & ( flagsA >> 3 ) );
		int axisB = countr_zero_32( flagsB & ( flagsB >> 3 ) );

		EdgePair bestEdgePair = { .sep = -FLT_MAX, .axisA = -1, .axisB = -1 };
		if ( voxVoxTestEdgePair( &vv, edgeExts, d, flagsA, flagsB, axisA, axisB, &bestEdgePair ) )
			continue;

		// check that the edge pair was valid
		if ( bestEdgePair.axisA == -1 )
			continue;

		// get pA and pB from the best edge pair
		b3Vec3 pA = b3Add( centerA, bestEdgePair.offsetA );
		b3Vec3 pB = b3Add( centerBInA, bestEdgePair.offsetB );

		// get the edge direction vectors for A and B in A's local space
		// For A, the edge direction is along axisA
		// For B, the edge direction is along axisB in A's local space, which is
		// conveniently the corresponding column of the transformation matrix.
		// And since voxels are unit width, the normal vector is all we need.
		b3Vec3 eA = { 0 };
		FLT( eA, axisA ) = 1.0f;
		b3Vec3 eB = COLUMN( vv.bToAMat, axisB );

		// compute the closest points on the two edges
		b3SegmentDistanceResult result = b3LineDistance( pA, eA, pB, eB );
		if ( !( 0.0f <= result.fraction1 && result.fraction1 < 1.0f ) ||
			 !( 0.0f <= result.fraction2 && result.fraction2 < 1.0f ) )
			continue;

		// create the contact point in the local manifold
		float separation = b3Dot( bestEdgePair.normal, b3Sub( result.point2, result.point1 ) );
		b3Vec3 point = b3MulSV( 0.5f, b3Add( result.point1, result.point2 ) );

		b3LocalManifold* m = context->manifoldBuffer + context->manifoldCount++;
		m->normal = bestEdgePair.normal;
		m->points = context->pointBuffer + context->pointCount++;

		m->points[0].point = b3MulSV( context->voxelsA.scale, point );
		m->points[0].separation = separation * context->voxelsA.scale;
		m->pointCount = 1;
	}

	for ( int v = 0; v < vv.fullPairs.count; v++ )
	{
		b3Vec3 centerA = vv.fullPairs.pairs[v].centerA;
		b3Vec3 centerB = vv.fullPairs.pairs[v].centerB;
		b3Vec3 centerAInB = transformPointMat( vv.aToBMat, vv.aToBVec, centerA );
		b3Vec3 centerBInA = transformPointMat( vv.bToAMat, vv.bToAVec, centerB );
		uint8_t flagsA = vv.fullPairs.pairs[v].flagsA;
		uint8_t flagsB = vv.fullPairs.pairs[v].flagsB;
		b3Vec3 extentsAInB = vv.extentsAInB[0];
		b3Vec3 extentsBInA = vv.extentsBInA[0];
		b3Vec3 d = b3Sub( centerBInA, centerA );
		b3Vec3 dInB = b3Sub( centerAInB, centerB );

		// perform SAT tests for voxel-voxel. These tests are stricter than the tree-intersection as we use
		// the flags to determine which axes should use speculative distance (if neighbor, no speculative distance)
		// We need to get best separation and feature axis for MTV anyway.

		// SAT test for A's faces against B
		float bestSepA = -FLT_MAX;
		int bestAxisA = -1;
		int bestSignA = -1;
		if ( voxVoxFaceSAT( extentsBInA, d, flagsA, vv.specDist, &bestSepA, &bestAxisA, &bestSignA ) )
			continue;

		// SAT test for B's faces against A
		float bestSepB = -FLT_MAX;
		int bestAxisB = -1;
		int bestSignB = -1;
		if ( voxVoxFaceSAT( extentsAInB, dInB, flagsB, vv.specDist, &bestSepB, &bestAxisB, &bestSignB ) )
			continue;

		// SAT test for edge-edge axes against each other
		EdgePair bestEdgePair = { .sep = -FLT_MAX, .axisA = -1, .axisB = -1 };
		if ( voxVoxEdgeSAT( &vv, edgeExts, d, flagsA, flagsB, &bestEdgePair ) )
			continue;

		int preClipManifoldCount = context->manifoldCount;
		int preClipPointCount = context->pointCount;
		float clipSep = -FLT_MAX;
		if ( bestSepA > bestSepB )
		{
			// get the incident face on B using the reference face
			b3Vec3 supportDir = supportDirsAInB[bestAxisA][bestSignA];
			b3Vec3 outPoints[B3_MAX_CLIP_POINTS];
			int outCount =
				voxVoxClipPoly( centerA, bestAxisA, flagsA, centerBInA, flagsB, vv.bToAMat, supportDir, outPoints );

			if ( outCount > 0 )
			{
				// prepare the local manifold
				b3LocalManifold* m = context->manifoldBuffer + context->manifoldCount++;
				m->normal = (b3Vec3){ 0 };
				FLT( m->normal, bestAxisA ) = bestSignA == 1 ? 1.0f : -1.0f;
				m->points = context->pointBuffer + context->pointCount;
				m->pointCount = 0;

				// add contacts for each point that survived clipping
				for ( int i = 0; i < outCount; i++ )
				{
					b3Vec3 pt = outPoints[i];
					float vhit = FLT( pt, bestAxisA );
					float vvox = FLT( centerA, bestAxisA ) + ( bestSignA == 1 ? 0.5f : -0.5f );
					float sep = bestSignA == 1 ? vhit - vvox : vvox - vhit;
					FLT( pt, bestAxisA ) = ( vhit + vvox ) * 0.5f;

					m->points[m->pointCount].point = b3MulSV( context->voxelsA.scale, pt );
					m->points[m->pointCount].separation = sep * context->voxelsA.scale;
					m->pointCount++;
					context->pointCount++;

					clipSep = b3MaxFloat( clipSep, sep );
				}
			}
		}
		else if ( bestAxisB >= 0 )
		{
			// get the incident face on A using the reference face
			b3Vec3 supportDir = supportDirsBInA[bestAxisB][bestSignB];
			b3Vec3 outPoints[B3_MAX_CLIP_POINTS];
			int outCount =
				voxVoxClipPoly( centerB, bestAxisB, flagsB, centerAInB, flagsA, vv.aToBMat, supportDir, outPoints );

			if ( outCount > 0 )
			{
				// prepare the local manifold
				b3LocalManifold* m = context->manifoldBuffer + context->manifoldCount++;
				m->normal = supportDir;
				m->points = context->pointBuffer + context->pointCount;
				m->pointCount = 0;

				// add contacts for each point that survived clipping
				for ( int i = 0; i < outCount; i++ )
				{
					b3Vec3 pt = outPoints[i];
					float vhit = FLT( pt, bestAxisB );
					float vvox = FLT( centerB, bestAxisB ) + ( bestSignB == 1 ? 0.5f : -0.5f );
					float sep = bestSignB == 1 ? vhit - vvox : vvox - vhit;
					FLT( pt, bestAxisB ) = ( vhit + vvox ) * 0.5f;
					pt = transformPointMat( vv.bToAMat, vv.bToAVec, pt );

					m->points[m->pointCount].point = b3MulSV( context->voxelsA.scale, pt );
					m->points[m->pointCount].separation = sep * context->voxelsA.scale;
					m->pointCount++;
					context->pointCount++;

					clipSep = b3MaxFloat( clipSep, sep );
				}
			}
		}

		if ( bestEdgePair.axisA != -1 && bestEdgePair.sep > clipSep + edgeTolerance )
		{
			// get pA and pB from the best edge pair
			b3Vec3 pA = b3Add( centerA, bestEdgePair.offsetA );
			b3Vec3 pB = b3Add( centerBInA, bestEdgePair.offsetB );

			// get the edge direction vectors for A and B in A's local space
			// For A, the edge direction is along axisA
			// For B, the edge direction is along axisB in A's local space, which is
			// conveniently the corresponding column of the transformation matrix.
			// And since voxels are unit width, the normal vector is all we need.
			b3Vec3 eA = { 0 };
			FLT( eA, bestEdgePair.axisA ) = 1.0f;
			b3Vec3 eB = COLUMN( vv.bToAMat, bestEdgePair.axisB );

			// compute the closest points on the two edges
			b3SegmentDistanceResult result = b3LineDistance( pA, eA, pB, eB );
			if ( !( 0.0f <= result.fraction1 && result.fraction1 < 1.0f ) ||
				 !( 0.0f <= result.fraction2 && result.fraction2 < 1.0f ) )
				continue;

			// replace the contact point with the midpoint of the closest points on the edges
			context->manifoldCount = preClipManifoldCount;
			context->pointCount = preClipPointCount;
			float separation = b3Dot( bestEdgePair.normal, b3Sub( result.point2, result.point1 ) );
			b3Vec3 point = b3MulSV( 0.5f, b3Add( result.point1, result.point2 ) );

			b3LocalManifold* m = context->manifoldBuffer + context->manifoldCount++;
			m->normal = bestEdgePair.normal;
			m->points = context->pointBuffer + context->pointCount++;

			m->points[0].point = b3MulSV( context->voxelsA.scale, point );
			m->points[0].separation = separation * context->voxelsA.scale;
			m->pointCount = 1;
		}
	}

	*collMs = b3GetMilliseconds( ticks );
}

typedef struct VoxCluster
{
	b3Vec3 normal;
	b3LocalManifoldPoint* points;
	int capacity;
	int count;
} VoxCluster;

static void reduceVoxelCluster( VoxCluster* cluster, b3Arena arena )
{
	// clustered voxel manifolds can sometimes result in some contact points being much deeper than others,
	// and the standard b3ReduceCluster will cull them if they are not the most exterior points of the manifold.
	// for this reason, before the standard reducer, we cull points that are more separated than 1 std deviation from
	// the mean separation (but no culling for points deeper than the mean). This should ensure the normal cluster
	// reduction is still applied when points are mostly aligned along the same plane.
	if ( cluster->count > 4 )
	{
		float avgSep = 0.0f;
		for ( int i = 0; i < cluster->count; i++ )
		{
			avgSep += cluster->points[i].separation;
		}

		avgSep /= cluster->count;

		float variance = 0.0f;
		for ( int i = 0; i < cluster->count; i++ )
		{
			float diff = cluster->points[i].separation - avgSep;
			variance += diff * diff;
		}
		variance /= cluster->count;

		// Cull points that are more separated than 1 standard deviation from the mean.
		// We also want to make sure we cull points that have positive separation, as we do not want
		// to discard any points that actually need active collision resolution.
		int outCount = 0;
		float threshold = b3MaxFloat( avgSep + sqrtf( variance ), B3_LINEAR_SLOP );
		for ( int i = 0; i < cluster->count; i++ )
		{
			if ( cluster->points[i].separation < threshold )
			{
				cluster->points[outCount++] = cluster->points[i];
			}
		}

		cluster->count = outCount;
	}

	cluster->count = b3ReduceCluster( cluster->points, cluster->count, cluster->normal, arena );
}

bool b3ComputeVoxelManifolds( b3World* world, int workerIndex, b3Contact* contact, const b3Shape* shapeA,
							  const b3WorldTransform* transformA, const b3Shape* shapeB,
							  const b3WorldTransform* transformB, const b3Arena* parentArena )
{
	B3_ASSERT( shapeA->type == b3_voxelShape );
	B3_ASSERT( shapeB->type == b3_voxelShape || shapeB->type == b3_sphereShape || shapeB->type == b3_capsuleShape ||
			   shapeB->type == b3_hullShape );
	B3_UNUSED( workerIndex );

	// uint64_t ticks = b3GetTicks();

	b3WorldTransform xfA = *transformA;
	b3WorldTransform xfB = *transformB;

	// Local copy so the allocations are released on return
	b3Arena arena = *parentArena;

	VoxCollideContext context = { 0 };
	float isectMs = 0.0f;
	float collMs = 0.0f;
	context.voxelsA = shapeA->voxels;
	context.contact = &contact->voxelContact;
	context.pointBuffer = b3Bump( &arena, POINT_BUFFER_CAPACITY * sizeof( b3LocalManifoldPoint ) );
	context.manifoldBuffer = b3Bump( &arena, MANIFOLD_BUFFER_CAPACITY * sizeof( b3LocalManifold ) );

	b3Transform transformBtoA = b3InvMulWorldTransforms( xfA, xfB );

	if ( shapeB->type == b3_sphereShape )
	{
		context.sphereB = &shapeB->sphere;
		collideVoxSphere( &context, transformBtoA, arena );
	}
	else if ( shapeB->type == b3_capsuleShape )
	{
		context.capsuleB = &shapeB->capsule;
		collideVoxCapsule( &context, transformBtoA, arena );
	}
	else if ( shapeB->type == b3_hullShape )
	{
		context.hullB = shapeB->hull;
		collideVoxHull( &context, transformBtoA, arena );
	}
	else
	{
		B3_ASSERT( shapeB->type == b3_voxelShape );
		context.voxelsB = shapeB->voxels;
		collideVoxVox( &context, transformBtoA, arena, &isectMs, &collMs );
	}

	if ( context.manifoldCount == 0 )
	{
		// Avoid the call in the common case of no manifold. This path is hot for non-touching contacts.
		if ( contact->manifoldCount > 0 )
		{
			b3ResizeContactManifolds( world, contact, 0 );
		}

		return false;
	}

	// float collideMs = b3GetMilliseconds( ticks );

	// Cluster the manifolds by normal direction.
	const float clusterThreshold = 0.996f;
	VoxCluster* clusters = b3Bump( &arena, context.manifoldCount * sizeof( VoxCluster ) );
	int* clusterMemberships = b3Bump( &arena, context.manifoldCount * sizeof( int ) );
	int clusterCount = 0;
	for ( int i = 0; i < context.manifoldCount; i++ )
	{
		clusterMemberships[i] = B3_NULL_INDEX;

		const b3LocalManifold* m = context.manifoldBuffer + i;

		for ( int j = 0; j < clusterCount; j++ )
		{
			VoxCluster* cluster = clusters + j;
			if ( b3Dot( m->normal, cluster->normal ) > clusterThreshold )
			{
				clusterMemberships[i] = j;
				cluster->capacity += m->pointCount;
				break;
			}
		}

		if ( clusterMemberships[i] != B3_NULL_INDEX )
			continue;

		VoxCluster* cluster = clusters + clusterCount;
		cluster->normal = m->normal;
		clusterMemberships[i] = clusterCount;
		cluster->capacity = m->pointCount;
		cluster->count = 0;
		clusterCount++;
	}

	// cull clusters greater than B3_MAX_MANIFOLDS
	if ( clusterCount > B3_MAX_MANIFOLDS )
	{
		float* clusterSeparations = b3Bump( &arena, clusterCount * sizeof( float ) );
		int* clusterRemap = b3Bump( &arena, clusterCount * sizeof( int ) );
		for ( int i = 0; i < clusterCount; ++i )
		{
			clusterSeparations[i] = FLT_MAX;
			clusterRemap[i] = B3_NULL_INDEX;
		}

		// Compute cluster separations.
		for ( int i = 0; i < context.manifoldCount; ++i )
		{
			const b3LocalManifold* manifold = context.manifoldBuffer + i;
			int clusterIndex = clusterMemberships[i];
			for ( int j = 0; j < manifold->pointCount; ++j )
			{
				clusterSeparations[clusterIndex] =
					b3MinFloat( clusterSeparations[clusterIndex], manifold->points[j].separation );
			}
		}

		int keptCount = 0;

		// If there are 8 or more manifolds then find the best per octant region.
		if ( B3_MAX_MANIFOLDS >= 8 )
		{
			int octantClusters[8] = { B3_NULL_INDEX, B3_NULL_INDEX, B3_NULL_INDEX, B3_NULL_INDEX,
									  B3_NULL_INDEX, B3_NULL_INDEX, B3_NULL_INDEX, B3_NULL_INDEX };
			for ( int i = 0; i < clusterCount; ++i )
			{
				b3Vec3 normal = clusters[i].normal;
				int octant = ( normal.x > 0.0f ? 1 : 0 ) | ( normal.y > 0.0f ? 2 : 0 ) | ( normal.z > 0.0f ? 4 : 0 );
				int best = octantClusters[octant];
				if ( best == B3_NULL_INDEX || clusterSeparations[i] < clusterSeparations[best] )
				{
					octantClusters[octant] = i;
				}
			}

			for ( int i = 0; i < 8; ++i )
			{
				if ( octantClusters[i] != B3_NULL_INDEX )
				{
					// This cluster wins the octant.
					clusterRemap[octantClusters[i]] = 0;
					keptCount += 1;
				}
			}
		}

		// If the octant culling left some capacity then find the deepest remaining clusters.
		while ( keptCount < B3_MAX_MANIFOLDS )
		{
			int best = B3_NULL_INDEX;
			for ( int i = 0; i < clusterCount; ++i )
			{
				if ( clusterRemap[i] != B3_NULL_INDEX )
				{
					continue;
				}

				if ( best == B3_NULL_INDEX || clusterSeparations[i] < clusterSeparations[best] )
				{
					best = i;
				}
			}

			B3_ASSERT( best != B3_NULL_INDEX );

			// This cluster wins the separation test.
			clusterRemap[best] = 0;
			keptCount += 1;
		}

		// Remap the winning clusters.
		keptCount = 0;
		for ( int i = 0; i < clusterCount; ++i )
		{
			if ( clusterRemap[i] != B3_NULL_INDEX )
			{
				clusters[keptCount] = clusters[i];
				clusterRemap[i] = keptCount;
				keptCount += 1;
			}
		}

		for ( int i = 0; i < context.manifoldCount; ++i )
		{
			clusterMemberships[i] = clusterRemap[clusterMemberships[i]];
		}

		clusterCount = keptCount;
	}

	// Initialize the clusters
	b3LocalManifoldPoint* clusterPoints = b3Bump( &arena, context.pointCount * sizeof( b3LocalManifoldPoint ) );
	for ( int i = 0, j = 0; i < clusterCount; i++ )
	{
		VoxCluster* cluster = clusters + i;
		cluster->points = clusterPoints + j;
		j += cluster->capacity;
	}

	// Clone candidate points into the clusters
	for ( int i = 0; i < context.manifoldCount; i++ )
	{
		int clusterIndex = clusterMemberships[i];
		if ( clusterIndex == B3_NULL_INDEX )
			continue;

		VoxCluster* cluster = clusters + clusterIndex;
		const b3LocalManifold* m = context.manifoldBuffer + i;
		for ( int j = 0; j < m->pointCount; j++ )
		{
			b3LocalManifoldPoint* dstPt = cluster->points + cluster->count++;
			dstPt->point = m->points[j].point;
			dstPt->separation = m->points[j].separation;
		}
	}

	// Reduce clusters
	for ( int i = 0; i < clusterCount; i++ )
	{
		reduceVoxelCluster( clusters + i, arena );
	}

	// Make a temporary copy of previous manifolds
	int oldManifoldCount = contact->manifoldCount;
	b3Manifold* oldManifolds = NULL;
	if ( oldManifoldCount > 0 )
	{
		oldManifolds = b3Bump( &arena, oldManifoldCount * sizeof( b3Manifold ) );
		memcpy( oldManifolds, contact->manifolds, oldManifoldCount * sizeof( b3Manifold ) );
	}

	// Resize and zero manifolds
	b3ResizeContactManifolds( world, contact, clusterCount );
	b3Manifold* manifolds = contact->manifolds;

	bool* consumed = NULL;
	if ( oldManifoldCount > 0 )
	{
		consumed = b3Bump( &arena, oldManifoldCount * sizeof( bool ) );
		memset( consumed, 0, oldManifoldCount * sizeof( bool ) );
	}

	b3Matrix3 matrixA = b3MakeMatrixFromQuat( xfA.q );

	const float normalMatchTolerance = 0.995f;
	for ( int i = 0; i < clusterCount; i++ )
	{
		VoxCluster* cluster = clusters + i;
		int pointCount = cluster->count;
		B3_ASSERT( 0 < pointCount && pointCount <= B3_MAX_MANIFOLD_POINTS );

		b3Manifold* manifold = manifolds + i;
		manifold->pointCount = pointCount;
		manifold->normal = b3MulMV( matrixA, cluster->normal );

		float bestDot = normalMatchTolerance;
		int bestIndex = B3_NULL_INDEX;

		for ( int j = 0; j < oldManifoldCount; j++ )
		{
			if ( consumed[j] == true )
			{
				continue;
			}

			float dot = b3Dot( oldManifolds[j].normal, manifold->normal );
			if ( dot > bestDot )
			{
				bestIndex = j;
				bestDot = dot;
			}
		}

		b3Manifold* matchedManifold = NULL;
		if ( bestIndex != B3_NULL_INDEX )
		{
			matchedManifold = oldManifolds + bestIndex;
			manifold->frictionImpulse = matchedManifold->frictionImpulse;
			manifold->rollingImpulse = matchedManifold->rollingImpulse;
			manifold->twistImpulse = matchedManifold->twistImpulse;
			consumed[bestIndex] = true;
		}

		for ( int j = 0; j < pointCount; j++ )
		{
			const b3LocalManifoldPoint* source = cluster->points + j;
			b3ManifoldPoint* target = manifold->points + j;
			// Contact points are computed in frame A
			target->anchorA = b3MulMV( matrixA, source->point );
			target->anchorB = b3Add( target->anchorA, b3SubPos( xfA.p, xfB.p ) );
			target->separation = source->separation;
			target->featureId = 1;

			// Preserve normal impulse if possible
			if ( matchedManifold != NULL )
			{
				int oldPointCount = matchedManifold->pointCount;
				for ( int k = 0; k < oldPointCount; k++ )
				{
					b3ManifoldPoint* oldPt = matchedManifold->points + k;

					if ( b3DistanceSquared( oldPt->anchorA, target->anchorA ) < POINT_RECYCLE_TOL_2 &&
						 oldPt->featureId != 0 )
					{
						target->normalImpulse = oldPt->normalImpulse;
						target->persisted = true;

						// claimed
						oldPt->featureId = 0;
						break;
					}
				}
			}
		}
	}

	const b3SurfaceMaterial* materialsA = b3GetShapeMaterials( shapeA );
	const b3SurfaceMaterial* materialB = b3GetShapeMaterials( shapeB );
	b3Vec3 tangentVelocityA = b3Vec3_zero;

	// Update friction and restitution if the voxels have materials
	// TODO: Implement per-voxel material support
	/* if ( shapeA->materialCount > 0 )
	{
		float friction = 0.0f;
		float restitution = 0.0f;
		float sampleCount = 0.0f;

		const uint8_t* materialIndices;
		if ( shapeA->type == b3_meshShape )
		{
			materialIndices = b3GetMeshMaterialIndices( shapeA->mesh.data );
		}
		else
		{
			materialIndices = b3GetHeightFieldMaterialIndices( shapeA->heightField );
		}

		for ( int i = 0; i < clusterCount; i++ )
		{
			b3Manifold* manifold = manifolds + i;
			int pointCount = manifold->pointCount;
			for ( int j = 0; j < pointCount; j++ )
			{
				int triangleIndex = manifold->points[j].triangleIndex;
				int materialIndex;
				if ( shapeA->type == b3_meshShape )
				{
					materialIndex = materialIndices[triangleIndex];

					if ( materialMap != NULL )
					{
						materialIndex = materialMap[materialIndex];
					}
				}
				else
				{
					materialIndex = materialIndices[triangleIndex >> 1];
				}

				materialIndex = b3ClampInt( materialIndex, 0, shapeA->materialCount - 1 );
				b3SurfaceMaterial material = materialsA[materialIndex];
				friction += world->frictionCallback( material.friction, material.userMaterialId,
	materialB->friction, materialB->userMaterialId ); restitution += world->restitutionCallback(
	material.restitution, material.userMaterialId, materialB->restitution, materialB->userMaterialId );

				tangentVelocityA = b3Add( tangentVelocityA, material.tangentVelocity );

				sampleCount += 1.0f;
			}
		}

		if ( sampleCount > 0.0f )
		{
			float invCount = 1.0f / sampleCount;
			contact->friction = invCount * friction;
			contact->restitution = invCount * restitution;
			tangentVelocityA = b3MulSV( invCount, tangentVelocityA );
		}

		B3_ASSERT( b3IsValidFloat( contact->friction ) && contact->friction >= 0.0f );
		// B3_ASSERT( b3IsValidFloat( contact->restitution ) && contact->restitution >= 0.0f );
	}
	else */
	{
		// Keep these updated in case the values on the shapes are modified
		contact->friction = world->frictionCallback( materialsA[0].friction, materialsA[0].userMaterialId,
													 materialB->friction, materialB->userMaterialId );
		contact->restitution = world->restitutionCallback( materialsA[0].restitution, materialsA[0].userMaterialId,
														   materialB->restitution, materialB->userMaterialId );
		tangentVelocityA = materialsA[0].tangentVelocity;
	}

	tangentVelocityA = b3RotateVector( xfA.q, tangentVelocityA );

	float radiusB = 0.0f;
	if ( shapeB->type == b3_sphereShape )
	{
		radiusB = shapeB->sphere.radius;
	}
	else if ( shapeB->type == b3_capsuleShape )
	{
		radiusB = shapeB->capsule.radius;
	}
	else if ( shapeB->type == b3_hullShape )
	{
		radiusB = shapeB->hull->innerRadius;
	}

	contact->rollingResistance = materialB->rollingResistance * radiusB;

	b3Vec3 tangentVelocityB = b3RotateVector( xfB.q, materialB->tangentVelocity );
	contact->tangentVelocity = b3Sub( tangentVelocityA, tangentVelocityB );

	// float ms = b3GetMilliseconds( ticks );
	// b3Log( "Tree intersection took %f ms, obb collide took %f ms", isectMs, collMs - isectMs );
	// b3Log( "voxel collision: collide took %f ms, post-collide took %f ms", collideMs, ms - collideMs );
	// b3Log( "contact count: %d", context.pointCount );

	return true;
}
