// SPDX-FileCopyrightText: 2026 Ethan Rutherford
// SPDX-License-Identifier: MIT

#include "voxels.h"

#include "bits.h"
#include "math_internal.h"
#include "qsort.h"
#include "shape.h"

#include "box3d/base.h"
#include "box3d/collision.h"
#include "box3d/constants.h"

#include <string.h>

/// Voxel coordinate encoding and decoding

// Determine whether to use the native BMI2 instructions for voxel encoding and decoding,
// or fall back to a software implementation if the native BMI2 instructions are not available.
#if defined( __znver1__ ) || defined( __znver2__ )
// Force Zen 1 and Zen 2 to use the fast fallback math path
#define USE_NATIVE_BMI2 0
#elif defined( __BMI2__ ) || defined( __AVX2__ )
// GCC, Clang, and ICX automatically define __BMI2__ for Haswell+ or Zen3+
#define USE_NATIVE_BMI2 1
#include <immintrin.h>
#elif defined( _MSC_VER ) && ( defined( _M_X64 ) || defined( _M_AMD64 ) ) && defined( __AVX2__ )
// MSVC project-wide flag check (/arch:AVX2 or /arch:AVX512)
#define USE_NATIVE_BMI2 1
#include <intrin.h>
#else
#define USE_NATIVE_BMI2 0
#endif

#if USE_NATIVE_BMI2 == 1
// These masks interleave the bits of the integer x, y, and z coordinates of a voxel into a single 64-bit integer.
// The ordering resembles a morton code, but rather than interleaving them zyxzyx, they're interleaved zzyyxx, which
// orders the children of a node in a more traditional x + 4y + 16z order. This is not only easier to reason about for
// the average dev, but also allows for some useful bit shifting and masking operations when processing voxels en masse.
#define B3_VOXEL_X_MASK 0x00C30C30C30C30C3ULL
#define B3_VOXEL_Y_MASK 0x030C30C30C30C30CULL
#define B3_VOXEL_Z_MASK 0x0C30C30C30C30C30ULL

uint64_t b3EncodeVoxel( uint32_t x, uint32_t y, uint32_t z )
{
	return _pdep_u64( x, B3_VOXEL_X_MASK ) | _pdep_u64( y, B3_VOXEL_Y_MASK ) | _pdep_u64( z, B3_VOXEL_Z_MASK );
}
uint32_t b3DecodeVoxelX( uint64_t code )
{
	return (uint32_t)_pext_u64( code, B3_VOXEL_X_MASK );
}
uint32_t b3DecodeVoxelY( uint64_t code )
{
	return (uint32_t)_pext_u64( code, B3_VOXEL_Y_MASK );
}
uint32_t b3DecodeVoxelZ( uint64_t code )
{
	return (uint32_t)_pext_u64( code, B3_VOXEL_Z_MASK );
}
#else
static inline uint64_t depositPairs( uint64_t v )
{
	v &= 0x00000000000FFFFFULL;

	v = ( v | ( v << 32 ) ) & 0x000F00000000FFFFULL;
	v = ( v | ( v << 16 ) ) & 0x000F0000FF0000FFULL;
	v = ( v | ( v << 8 ) ) & 0x000F00F00F00F00FULL;
	v = ( v | ( v << 4 ) ) & 0x00C30C30C30C30C3ULL;

	return v;
}
static inline uint32_t extractPairs( uint64_t v )
{
	v &= 0x00C30C30C30C30C3ULL;

	v = ( v | ( v >> 4 ) ) & 0x000F00F00F00F00FULL;
	v = ( v | ( v >> 8 ) ) & 0x000F0000FF0000FFULL;
	v = ( v | ( v >> 16 ) ) & 0x000F00000000FFFFULL;
	v = ( v | ( v >> 32 ) ) & 0x00000000000FFFFFULL;

	return (uint32_t)v;
}

uint64_t b3EncodeVoxel( uint32_t x, uint32_t y, uint32_t z )
{
	return depositPairs( x ) | depositPairs( y ) << 2 | depositPairs( z ) << 4;
}
uint32_t b3DecodeVoxelX( uint64_t code )
{
	return extractPairs( code );
}
uint32_t b3DecodeVoxelY( uint64_t code )
{
	return extractPairs( code >> 2 );
}
uint32_t b3DecodeVoxelZ( uint64_t code )
{
	return extractPairs( code >> 4 );
}
#endif

/// Voxel bitmap creation and destruction

b3VoxelBitmap b3CreateVoxelBitmap( b3AABB bounds )
{
	b3VoxelBitmap bitmap = { 0 };
	bitmap.bounds.lowerBound = b3Floor( bounds.lowerBound );
	bitmap.bounds.upperBound = b3Ceil( bounds.upperBound );
	bitmap.extents = b3Sub( bitmap.bounds.upperBound, bitmap.bounds.lowerBound );
	bitmap.bitCount = (int)( bitmap.extents.x * bitmap.extents.y * bitmap.extents.z );
	bitmap.chunkCount = (int)( ( bitmap.bitCount + 63 ) / 64 );
	bitmap.bits = b3Alloc( bitmap.chunkCount * sizeof( uint64_t ) );
	memset( bitmap.bits, 0, bitmap.chunkCount * sizeof( uint64_t ) );
	return bitmap;
}

void b3DestroyVoxelBitmap( b3VoxelBitmap* bitmap )
{
	b3Free( bitmap->bits, bitmap->chunkCount * sizeof( uint64_t ) );
	bitmap->bits = NULL;
	bitmap->bitCount = 0;
	bitmap->chunkCount = 0;
}

B3_INLINE void getVoxelChunkAndBit( const b3VoxelBitmap* bm, uint32_t x, uint32_t y, uint32_t z, uint32_t* chunk,
									uint32_t* bit )
{
	uint32_t bitx = (uint32_t)( x - bm->bounds.lowerBound.x );
	uint32_t bity = (uint32_t)( y - bm->bounds.lowerBound.y );
	uint32_t bitz = (uint32_t)( z - bm->bounds.lowerBound.z );
	uint32_t bitIndex = (uint32_t)( ( bitz * bm->extents.y + bity ) * bm->extents.x + bitx );
	*chunk = bitIndex / 64;
	*bit = bitIndex % 64;
}

void b3SetVoxelInBitmap( b3VoxelBitmap* bitmap, uint32_t x, uint32_t y, uint32_t z )
{
	uint32_t chunkIndex, bitOffset;
	getVoxelChunkAndBit( bitmap, x, y, z, &chunkIndex, &bitOffset );
	bitmap->bits[chunkIndex] |= ( 1ull << bitOffset );
}

void b3ClearVoxelInBitmap( b3VoxelBitmap* bitmap, uint32_t x, uint32_t y, uint32_t z )
{
	uint32_t chunkIndex, bitOffset;
	getVoxelChunkAndBit( bitmap, x, y, z, &chunkIndex, &bitOffset );
	bitmap->bits[chunkIndex] &= ~( 1ull << bitOffset );
}

bool b3IsVoxelInBitmap( const b3VoxelBitmap* bitmap, uint32_t x, uint32_t y, uint32_t z )
{
	uint32_t chunkIndex, bitOffset;
	getVoxelChunkAndBit( bitmap, x, y, z, &chunkIndex, &bitOffset );
	return ( bitmap->bits[chunkIndex] & ( 1ull << bitOffset ) ) != 0;
}

static int countBits( const b3VoxelBitmap* bitmap )
{
	int count = 0;
	for ( int i = 0; i < bitmap->chunkCount; ++i )
		count += popcount_64( bitmap->bits[i] );

	return count;
}

/// Voxel helper functions

B3_INLINE bool hasChild( uint64_t occupancy, uint32_t bitIndex )
{
	return ( occupancy & ( 1ULL << bitIndex ) ) != 0;
}

B3_INLINE uint32_t getChildIndex( uint64_t occupancy, uint32_t bitIndex )
{
	return popcount_64( occupancy & ( ( 1ULL << bitIndex ) - 1 ) );
}

B3_INLINE uint32_t getChildBitIndex( b3Vec3 pos, int height )
{
	int offset = height << 1;
	b3Vec3i offsetPos = b3And( b3ShiftRight( b3ToVec3i( pos ), offset ), b3Vec3iOf( 0x3 ) );
	return offsetPos.x | ( offsetPos.y << 2 ) | ( offsetPos.z << 4 );
}

/// Voxel shape creation and destruction

b3VoxelData* b3CreateVoxels( const b3VoxelsDef* def )
{
	// sort the voxel coordinates for efficient BVH construction, if not already sorted
	if ( !def->isPresorted )
	{
#define LESS( i, j ) ( def->voxels[(int)( i )].encoded < def->voxels[(int)( j )].encoded )
#define SWAP( i, j )                                                                                                   \
	do                                                                                                                 \
	{                                                                                                                  \
		b3VoxelDef tmp_ = def->voxels[(int)( i )];                                                                     \
		def->voxels[(int)( i )] = def->voxels[(int)( j )];                                                             \
		def->voxels[(int)( j )] = tmp_;                                                                                \
	}                                                                                                                  \
	while ( 0 )

		QSORT( def->voxelCount, LESS, SWAP );

#undef LESS
#undef SWAP
	}

	// STAGE 1: iterate through the voxel list and count the number of bytes required to store the BVH.
	// The number of nodes is equal to the number of unique parent nodes in the 64-tree hierarchy.
	// After the nodes, we also need one byte per voxel to store the material index, so the total byte count is
	// structSize + (nodeCount * nodeSize) + (def->voxelCount * attrSize).

	// Voxel coordinates encode a 64-tree hierarchy, where each 6 bits of the encoded coordinate represents a child node
	// in the tree. Since the voxel list is sorted, the last voxel in the list will have the largest encoded coordinate.
	// The tree height required to encompass all the voxels is therefore log base 64 of the largest voxel coordinate,
	// which we can compute with bit intrinsics by computing the highest set bit (log base 2) and dividing by 6 (log
	// base 64).

	// Another way to consider this is that the nodes each represent a 4x4x4 voxel volume, so the tree height needed to
	// encompass the entire volume is log base 4 of the largest axis of the total bounds. The naive way to compute this
	// would be to first find the largest x, y, and z coordinates, then compute the log base 4 of the largest axis.
	// However, since the bits of the x, y, and z coordinates are interleaved in the encoded voxel coordinate, we can
	// find the largest axis for any given voxel by simply finding the highest set bit. Furthermore, since the voxels
	// are sorted in ascending numeric order, the last voxel in the list will naturally be the one with the highest set
	// bit, and therefore the largest axis. Divide the bit index by 3, since there are 3 axes, and then divide by 2 to
	// convert from log base 2 to log base 4, and we have the tree height. This is equivalent to dividing by 6, which is
	// the number of bits per level in the 64-tree hierarchy.

	uint32_t treeHeight = msb_64( def->voxels[def->voxelCount - 1].encoded ) / 6;

	// node count is initialized to the tree height (plus one for the root node),
	// this represents the number of nodes between the root and the first voxel.
	// also track number of nodes per layer, to initialize offsets later.
	int nodeCount = treeHeight + 1;
	int countByLayer[B3_MAX_TREE_HEIGHT] = { 0 };
	for ( int i = 0; i < nodeCount; i++ )
		countByLayer[i] = 1;

	float maxWidth = (float)( 4 << ( treeHeight * 2 ) );
	b3VoxelBitmap bitmap = b3CreateVoxelBitmap( (b3AABB){ b3Vec3Of( 0 ), b3Vec3Of( maxWidth ) } );
	b3VoxelBitmap xProj = b3CreateVoxelBitmap( (b3AABB){ b3Vec3Of( 0 ), (b3Vec3){ 1, maxWidth, maxWidth } } );
	b3VoxelBitmap yProj = b3CreateVoxelBitmap( (b3AABB){ b3Vec3Of( 0 ), (b3Vec3){ maxWidth, 1, maxWidth } } );
	b3VoxelBitmap zProj = b3CreateVoxelBitmap( (b3AABB){ b3Vec3Of( 0 ), (b3Vec3){ maxWidth, maxWidth, 1 } } );
	uint64_t lastCode = def->voxels[0].encoded;
	b3Vec3i lastPos = { b3DecodeVoxelX( lastCode ), b3DecodeVoxelY( lastCode ), b3DecodeVoxelZ( lastCode ) };
	b3SetVoxelInBitmap( &bitmap, lastPos.x, lastPos.y, lastPos.z );
	b3AABB bounds = (b3AABB){
		{ (float)lastPos.x, (float)lastPos.y, (float)lastPos.z },
		{ (float)( lastPos.x + 1 ), (float)( lastPos.y + 1 ), (float)( lastPos.z + 1 ) },
	};
	for ( int i = 1; i < def->voxelCount; i++ )
	{
		uint64_t code = def->voxels[i].encoded;

		// count the number of unique parent nodes between the last voxel and the current voxel.
		// the xor results in a mask containing the highest differing bits, which (divided by 6)
		// gives the number of new ancestor nodes between this voxel and the common ancestor.
		int newCount = msb_64( lastCode ^ code ) / 6;
		nodeCount += newCount;
		lastCode = code;

		// update bounds
		uint32_t x = b3DecodeVoxelX( code );
		uint32_t y = b3DecodeVoxelY( code );
		uint32_t z = b3DecodeVoxelZ( code );
		b3Vec3 voxelPos = { (float)x, (float)y, (float)z };
		bounds.lowerBound = b3Min( bounds.lowerBound, voxelPos );
		bounds.upperBound = b3Max( bounds.upperBound, b3Add( voxelPos, b3Vec3Of( 1.0f ) ) );

		// mark the voxel in the bitmap, so we can later use it to classify voxels
		b3SetVoxelInBitmap( &bitmap, x, y, z );
		b3SetVoxelInBitmap( &xProj, 0, y, z );
		b3SetVoxelInBitmap( &yProj, x, 0, z );
		b3SetVoxelInBitmap( &zProj, x, y, 0 );

		// increment the count of nodes per layer affected
		for ( int layer = 0; layer < newCount; layer++ )
			countByLayer[layer]++;
	}

	// count the number of occupied voxels in each projection
	int xProjCount = countBits( &xProj );
	int yProjCount = countBits( &yProj );
	int zProjCount = countBits( &zProj );

	// STAGE 2: allocate the voxel data and fill in the header information.
	// with the node count computed, we can now compute the total byte count and allocate the voxel data.

	size_t byteCount = b3AlignUp8( sizeof( b3VoxelData ) );
	size_t nodeOffset = byteCount;
	byteCount += b3AlignUp8( nodeCount * sizeof( b3VoxelNode ) );
	size_t extOffset = byteCount;
	byteCount += b3AlignUp8( countByLayer[0] * sizeof( b3VoxelNodeExt ) );
	size_t voxelsOffset = byteCount;
	byteCount += b3AlignUp8( def->voxelCount * sizeof( b3VoxelAttrs ) );

	b3VoxelData* voxels = b3Alloc( byteCount );

	// zero initialize for determinism
	memset( voxels, 0, byteCount );

	voxels->version = B3_VOXEL_VERSION;
	voxels->byteCount = (uint32_t)byteCount;
	voxels->bounds = bounds;
	voxels->projectedArea = (b3Vec3){ (float)xProjCount, (float)yProjCount, (float)zProjCount };
	voxels->treeHeight = treeHeight;
	voxels->nodeOffset = (uint32_t)nodeOffset;
	voxels->nodeCount = (uint32_t)nodeCount;
	voxels->extOffset = (uint32_t)extOffset;
	voxels->extCount = (uint32_t)countByLayer[0];
	voxels->voxelOffset = (uint32_t)voxelsOffset;
	voxels->voxelCount = (uint32_t)def->voxelCount;

	// STAGE 3: iterate through the voxel list and fill in the BVH nodes and material indices.
	// while we iterate through the voxel list, we can also compute the local AABB of the voxel volume,
	// which is the minimum and maximum voxel coordinates in each axis.

	// set up stack for iterative traversal of the voxel list and BVH construction.
	typedef struct StackFrame
	{
		// current node in this stack frame
		b3VoxelNode* node;
		// current offset of the next child node to be added on this layer
		uint32_t layerOffset;
	} StackFrame;

	StackFrame stack[B3_MAX_TREE_HEIGHT];
	memset( stack, 0, sizeof( stack ) );
	for ( int i = treeHeight; i > 0; i-- )
		stack[i].layerOffset = stack[i + 1].layerOffset + countByLayer[i];

	uint8_t* nodeStart = (uint8_t*)voxels + nodeOffset;
	uint8_t* extStart = (uint8_t*)voxels + extOffset;
	uint8_t* attrStart = (uint8_t*)voxels + voxelsOffset;
	uint32_t nextExtOffset = 0;

	uint32_t height = treeHeight;
	stack[height].node = (b3VoxelNode*)( nodeStart );
	stack[height].node->childrenOffset = treeHeight == 0 ? 0 : 1 * sizeof( b3VoxelNode );
	for ( int i = 0; i < def->voxelCount; )
	{
		// walk down tree until leaf node, creating intermediate nodes along the way.
		while ( height > 0 )
		{
			b3VoxelNode* node = stack[height].node;
			uint64_t code = def->voxels[i].encoded;

			// compute the child index and set occupancy bit
			int childIndex = ( code >> ( height * 6 ) ) & 0x3F;
			node->occupancy |= ( 1ULL << childIndex );

			// create and initialize child node
			b3VoxelNode* childNode = (b3VoxelNode*)( nodeStart ) + stack[height].layerOffset;
			stack[height].layerOffset++;

			// push child node onto stack and continue down the tree
			stack[--height].node = childNode;
			childNode->childrenOffset =
				height == 0 ? i * sizeof( b3VoxelAttrs ) : stack[height].layerOffset * sizeof( b3VoxelNode );
		}

		// at leaf node, set the extended metadata offset for this node.
		stack[height].node->extOffset = nextExtOffset;
		nextExtOffset += sizeof( b3VoxelNodeExt );

		// add voxels until we reach a voxel with a different parent node
		while ( height == 0 )
		{
			uint64_t code = def->voxels[i].encoded;
			uint32_t bitIndex = code & 0x3F;

			stack[height].node->occupancy |= 1ULL << bitIndex;
			b3VoxelAttrs* attrs = (b3VoxelAttrs*)( attrStart ) + i;
			attrs->matIndex = def->voxels[i].matIndex;

			// classify the voxel based on its neighbors
			uint32_t x = b3DecodeVoxelX( code );
			uint32_t y = b3DecodeVoxelY( code );
			uint32_t z = b3DecodeVoxelZ( code );
			if ( x < voxels->bounds.upperBound.x - 1 && b3IsVoxelInBitmap( &bitmap, x + 1, y, z ) )
				attrs->flags |= b3_posXNeighbor;
			if ( y < voxels->bounds.upperBound.y - 1 && b3IsVoxelInBitmap( &bitmap, x, y + 1, z ) )
				attrs->flags |= b3_posYNeighbor;
			if ( z < voxels->bounds.upperBound.z - 1 && b3IsVoxelInBitmap( &bitmap, x, y, z + 1 ) )
				attrs->flags |= b3_posZNeighbor;
			if ( x > voxels->bounds.lowerBound.x && b3IsVoxelInBitmap( &bitmap, x - 1, y, z ) )
				attrs->flags |= b3_negXNeighbor;
			if ( y > voxels->bounds.lowerBound.y && b3IsVoxelInBitmap( &bitmap, x, y - 1, z ) )
				attrs->flags |= b3_negYNeighbor;
			if ( z > voxels->bounds.lowerBound.z && b3IsVoxelInBitmap( &bitmap, x, y, z - 1 ) )
				attrs->flags |= b3_negZNeighbor;

			// precompute the voxel classification based on the neighbor flags.
			// A corner voxel is a voxel which is not enclosed by neighbors on any axis.
			// An edge voxel is a voxel which is enclosed by neighbors in exactly one axis.
			// A face voxel is a voxel which is enclosed by neighbors in exactly two axes.
			// Voxels enclosed on all sides are occluded and generally ignored during collision.
			bool isEdgeX = ( attrs->flags & b3_voxXsMask ) == b3_voxXsMask;
			bool isEdgeY = ( attrs->flags & b3_voxYsMask ) == b3_voxYsMask;
			bool isEdgeZ = ( attrs->flags & b3_voxZsMask ) == b3_voxZsMask;

			b3VoxelNodeExt* ext = (b3VoxelNodeExt*)( extStart + stack[height].node->extOffset );
			if ( !isEdgeX && !isEdgeY && !isEdgeZ )
			{
				attrs->flags |= b3_isCornerVoxel;
				ext->corners |= 1ULL << bitIndex;
			}
			else if ( isEdgeX + isEdgeY + isEdgeZ == 1 )
			{
				attrs->flags |= b3_isEdgeVoxel;
				ext->edges |= 1ULL << bitIndex;
			}
			else if ( isEdgeX + isEdgeY + isEdgeZ == 2 )
			{
				attrs->flags |= b3_isFaceVoxel;
				ext->faces |= 1ULL << bitIndex;
			}

			// compute the height of the common ancestor between this voxel and the next voxel. if the height is greater
			// than zero, we jump back up the tree to the common ancestor and continue from there.
			height = ++i < def->voxelCount ? (uint32_t)msb_64( code ^ def->voxels[i].encoded ) / 6 : treeHeight + 1;
		}
	}

	voxels->hash = 0;
	voxels->hash = b3Hash64NonZero( (uint8_t*)voxels, voxels->byteCount );
	b3DestroyVoxelBitmap( &bitmap );
	b3DestroyVoxelBitmap( &xProj );
	b3DestroyVoxelBitmap( &yProj );
	b3DestroyVoxelBitmap( &zProj );

	return voxels;
}

void b3DestroyVoxels( b3VoxelData* voxels )
{
	b3Free( voxels, voxels->byteCount );
}

/// Voxel shape property computation

typedef struct MassAppenderContext
{
	const b3Voxels* shape;
	float baseDensity;
	b3SurfaceMaterial* materials;
	b3MassData massData;
	b3MassData* voxelMasses;
} MassAppenderContext;

static bool MassAppender( b3Vec3i pos, uint32_t index, void* context )
{
	MassAppenderContext* ma = (MassAppenderContext*)context;
	b3MassData* voxelMass = ma->voxelMasses + index;

	float x = ( (float)pos.x + 0.5f ) * ma->shape->scale;
	float y = ( (float)pos.y + 0.5f ) * ma->shape->scale;
	float z = ( (float)pos.z + 0.5f ) * ma->shape->scale;
	voxelMass->center = (b3Vec3){ x, y, z };

	b3VoxelAttrs* attrs = (b3VoxelAttrs*)( (uint8_t*)ma->shape->data + ma->shape->data->voxelOffset ) + index;
	float density = ma->materials == NULL ? ma->baseDensity : ma->materials[attrs->matIndex].density;
	voxelMass->mass = density * ma->shape->scale * ma->shape->scale * ma->shape->scale;

	float ixx = voxelMass->mass * ma->shape->scale * ma->shape->scale / 6.0f;
	voxelMass->inertia = b3MakeDiagonalMatrix( ixx, ixx, ixx );

	ma->massData.mass += voxelMass->mass;
	ma->massData.center = b3MulAdd( ma->massData.center, voxelMass->mass, voxelMass->center );
	return true;
}

b3MassData b3ComputeVoxelMass( const b3Voxels* shape, float baseDensity, b3SurfaceMaterial* materials )
{
	// compute the mass properties by iterating through voxels, computing the properties
	// per voxel, and then merging those properties into a final result.
	MassAppenderContext context = { 0 };
	context.shape = shape;
	context.baseDensity = baseDensity;
	context.materials = materials;
	context.voxelMasses = b3Alloc( shape->data->voxelCount * sizeof( b3MassData ) );
	memset( context.voxelMasses, 0, shape->data->voxelCount * sizeof( b3MassData ) );
	b3IterateVoxels( shape->data, MassAppender, &context );

	float invMass = 1.0f / context.massData.mass;
	context.massData.center = b3MulSV( invMass, context.massData.center );

	for ( uint32_t i = 0; i < shape->data->voxelCount; i++ )
	{
		b3MassData* voxelMass = context.voxelMasses + i;
		b3Vec3 offset = b3Sub( context.massData.center, voxelMass->center );
		b3Matrix3 inertia = b3AddMM( voxelMass->inertia, b3Steiner( voxelMass->mass, offset ) );
		context.massData.inertia = b3AddMM( context.massData.inertia, inertia );
	}

	b3Free( context.voxelMasses, shape->data->voxelCount * sizeof( b3MassData ) );

	return context.massData;
}

b3AABB b3ComputeVoxelAABB( const b3Voxels* shape, b3Transform transform )
{
	// theoretically we could compute a tighter AABB by iterating through the voxels, but even for
	// hulls and meshes box3D uses the following method instead. Narrow-phase collision, or ray casting,
	// will test intersection against the oriented bounding box before advancing to the actual intersection
	// logic, so the tradeoff most likely favors the faster AABB computation over the more accurate one.
	b3AABB bounds = { b3MulSV( shape->scale, shape->data->bounds.lowerBound ),
					  b3MulSV( shape->scale, shape->data->bounds.upperBound ) };
	return b3AABB_Transform( transform, bounds );
}

b3AABB b3ComputeSweptVoxelAABB( const b3Voxels* shape, b3Transform xf1, b3Transform xf2 )
{
	b3AABB aabb1 = b3ComputeVoxelAABB( shape, xf1 );
	b3AABB aabb2 = b3ComputeVoxelAABB( shape, xf2 );
	return b3AABB_Union( aabb1, aabb2 );
}

/// Voxel shape intersection tests

b3Vec3 b3ClosestPointVoxels( const b3Voxels* shape, b3Vec3 point, float* distance )
{
	const b3VoxelData* voxels = shape->data;
	point = b3MulSV( 1.0f / shape->scale, point );

	b3Vec3 bestPoint = { 0 };
	float bestDistSqr = FLT_MAX;

	typedef struct StackFrame
	{
		const b3VoxelNode* node;
		b3Vec3i pos;
		int height;
		float distSqr;
	} StackFrame;

	StackFrame stack[B3_MAX_TREE_HEIGHT * 64];
	int stackPtr = 1;

	uint8_t* nodeStart = (uint8_t*)voxels + voxels->nodeOffset;
	stack[0].node = (const b3VoxelNode*)( nodeStart );
	stack[0].pos = (b3Vec3i){ 0, 0, 0 };
	stack[0].height = voxels->treeHeight;
	stack[0].distSqr = 0.0f;

	while ( stackPtr > 0 )
	{
		stackPtr--;

		// bestDistSqr could have been updated since this node was added, so recheck
		if (stack[stackPtr].distSqr >= bestDistSqr)
			continue;

		const b3VoxelNode* node = stack[stackPtr].node;
		b3Vec3i pos = stack[stackPtr].pos;
		int height = stack[stackPtr].height;

		if ( height == 0 )
		{
			// leaf node: iterate through occupied voxels and update best distance
			// for performance, only consider the exterior voxels, skipping internal voxels.
			const b3VoxelNodeExt* ext = getVoxelNodeExt( voxels, node );
			uint64_t occupancy = ext->corners | ext->edges | ext->faces;
			while ( occupancy )
			{
				uint32_t bitIndex = countr_zero_64( occupancy );
				occupancy &= ~( 1ULL << bitIndex );

				b3Vec3 voxMin = {
					(float)( pos.x | ( ( bitIndex >> 0 ) & 0x3 ) ),
					(float)( pos.y | ( ( bitIndex >> 2 ) & 0x3 ) ),
					(float)( pos.z | ( ( bitIndex >> 4 ) & 0x3 ) ),
				};

				b3Vec3 closestPoint = b3Clamp( point, voxMin, b3Add( voxMin, b3Vec3Of( 1.0f ) ) );
				float distSqr = b3LengthSquared( b3Sub( point, closestPoint ) );
				if ( distSqr < bestDistSqr )
				{
					bestDistSqr = distSqr;
					bestPoint = closestPoint;
				}
			}
		}
		else
		{
			// intermediate node: add child nodes to the stack such that closer nodes are processed first
			int stackStart = stackPtr;
			uint64_t occupancy = node->occupancy;
			uint32_t childrenOffset = node->childrenOffset;

			while ( occupancy )
			{
				uint32_t bitIndex = countr_zero_64( occupancy );
				occupancy &= ~( 1ULL << bitIndex );
				uint32_t childIndex = popcount_64( node->occupancy & ( ( 1ULL << bitIndex ) - 1 ) );

				b3Vec3 nodeMin = {
					(float)( pos.x | ( ( bitIndex >> 0 ) & 0x3 ) << ( height * 2 ) ),
					(float)( pos.y | ( ( bitIndex >> 2 ) & 0x3 ) << ( height * 2 ) ),
					(float)( pos.z | ( ( bitIndex >> 4 ) & 0x3 ) << ( height * 2 ) ),
				};

				b3Vec3 nodeMax = b3Add( nodeMin, b3Vec3Of( (float)( 1 << ( height * 2 ) ) ) );
				b3Vec3 closestPoint = b3Clamp( point, nodeMin, nodeMax );
				float distSqr = b3LengthSquared( b3Sub( point, closestPoint ) );
				if ( distSqr < bestDistSqr )
				{
					// insert sort child node into stack
					int i = stackPtr;
					while ( i > stackStart && stack[i - 1].distSqr < distSqr )
					{
						stack[i] = stack[i - 1];
						i--;
					}

					stack[i].node =
						(const b3VoxelNode*)( nodeStart + childrenOffset + childIndex * sizeof( b3VoxelNode ) );
					stack[i].pos = (b3Vec3i){ (int)nodeMin.x, (int)nodeMin.y, (int)nodeMin.z };
					stack[i].height = height - 1;
					stack[i].distSqr = distSqr;
					stackPtr++;
				}
			}
		}
	}

	*distance = sqrtf( bestDistSqr ) * shape->scale;
	return b3MulSV( shape->scale, bestPoint );
}

bool b3OverlapVoxels( const b3Voxels* shape, b3Transform shapeTransform, const b3ShapeProxy* proxy )
{
	// TODO: This works, but it may be possible to do better. Ideally, we would check voxels ordered by closeness.
	// it's also possible a SAT-based overlap test would be more efficient than GJK for most shapes, but the B3 api
	// is defined to work on proxies instead of raw shapes, so I don't have access to the sphere/capsule/hull data
	// directly. Worse, with this API it is impossible to test voxel shapes against voxel shapes, as the proxy/GJK only
	// works on convex shapes. I'm not sure how I want to deal with that, I may have to extend the API to add new
	// overlap tests that take shapes as arguments instead of proxies.
	// That said, this function is not used by the engine itself, so it may not be worth optimizing at this point.
	// Without an extant use case, I don't want to spend any more time on this.
	B3_ASSERT( proxy->count > 0 );
	b3SimplexCache cache = { 0 };

	// get scaled local proxy
	b3Vec3 buffer[B3_MAX_SHAPE_CAST_POINTS];
	b3ShapeProxy localProxy = b3MakeLocalProxy( proxy, shapeTransform, buffer );
	float invScale = 1.0f / shape->scale;
	localProxy.radius *= invScale;
	for ( int i = 0; i < localProxy.count; i++ )
	{
		buffer[i] = b3MulSV( invScale, buffer[i] );
	}

	b3AABB aabb = b3ComputeProxyAABB( &localProxy );
	b3AABB q = computeVoxelBounds( shape->data, aabb.lowerBound, aabb.upperBound );
	if ( q.lowerBound.x >= q.upperBound.x || q.lowerBound.y >= q.upperBound.y || q.lowerBound.z >= q.upperBound.z )
		return false; // no voxels in the query bounds

	b3Vec3i lower = { (int)q.lowerBound.x, (int)q.lowerBound.y, (int)q.lowerBound.z };
	b3Vec3i upper = { (int)q.upperBound.x - 1, (int)q.upperBound.y - 1, (int)q.upperBound.z - 1 };

	b3DistanceInput input;
	input.proxyB = localProxy;
	input.transform = b3Transform_identity;
	input.useRadii = true;

#define filter( occupancy, pos, height ) filterOccupancy( occupancy, pos, lower, upper, height )
#define onVoxel( pos, index )                                                                                          \
	do                                                                                                                 \
	{                                                                                                                  \
		B3_UNUSED( index );                                                                                            \
		float x = (float)pos.x;                                                                                        \
		float y = (float)pos.y;                                                                                        \
		float z = (float)pos.z;                                                                                        \
		b3Vec3 boxVertices[] = {                                                                                       \
			{ x, y, z },		 { x + 1, y, z },	  { x, y + 1, z },	   { x, y, z + 1 },                            \
			{ x + 1, y + 1, z }, { x + 1, y, z + 1 }, { x, y + 1, z + 1 }, { x + 1, y + 1, z + 1 },                    \
		};                                                                                                             \
                                                                                                                       \
		input.proxyA = (b3ShapeProxy){ boxVertices, 8, 0.0f };                                                         \
		cache.count = 0;                                                                                               \
		b3DistanceOutput output = b3ShapeDistance( &input, &cache, NULL, 0 );                                          \
                                                                                                                       \
		float tolerance = 0.1f * B3_LINEAR_SLOP;                                                                       \
		if ( output.distance < tolerance )                                                                             \
		{                                                                                                              \
			return true;                                                                                               \
		}                                                                                                              \
	}                                                                                                                  \
	while ( 0 );

	B3_VOXEL_TREE_NAV( shape->data, filter, onVoxel );

#undef filter
#undef onVoxel

	return false;
}

static float rayBoxIntersect( b3Vec3 origin, b3Vec3 invDir, b3AABB bounds )
{
	b3Vec3 t1 = b3Mul( b3Sub( bounds.lowerBound, origin ), invDir );
	b3Vec3 t2 = b3Mul( b3Sub( bounds.upperBound, origin ), invDir );
	b3Vec3 tminDir = b3Min( t1, t2 );
	b3Vec3 tmaxDir = b3Max( t1, t2 );

	float tmin = b3MaxFloat( tminDir.x, b3MaxFloat( tminDir.y, tminDir.z ) );
	float tmax = b3MinFloat( tmaxDir.x, b3MinFloat( tmaxDir.y, tmaxDir.z ) );

	return ( tmax >= 0 && tmax >= tmin ) ? b3MaxFloat( tmin, 0.0f ) : INFINITY;
}

static float rayMarchVoxels( b3CastOutput* output, const b3VoxelData* shape, b3Vec3 origin, b3Vec3 dir, float t )
{
	b3Vec3i flipMask = { dir.x > 0, dir.y > 0, dir.z > 0 };
	uint32_t mirrorMask = ( flipMask.x ? 0x3 << 0 : 0 ) | ( flipMask.y ? 0x3 << 2 : 0 ) | ( flipMask.z ? 0x3 << 4 : 0 );
	b3Vec3 treeScale = b3Vec3Of( (float)( 1 << ( 2 * ( shape->treeHeight + 1 ) ) ) );

	origin = b3Select( flipMask, b3Sub( treeScale, origin ), origin );
	b3Vec3 exitBounds = b3Select( flipMask, b3Sub( treeScale, shape->bounds.upperBound ), shape->bounds.lowerBound );
	b3Vec3 upBounds = b3Select( flipMask, b3Sub( treeScale, shape->bounds.lowerBound ), shape->bounds.upperBound );

	b3Vec3 pos = b3Clamp( origin, exitBounds, b3Sub( upBounds, b3Vec3Of( 0.0001f ) ) );
	b3Vec3 absDir = b3Abs( dir );
	b3Vec3 invDir = { -1.0f / absDir.x, -1.0f / absDir.y, -1.0f / absDir.z };

	b3Vec3 sideDist = b3Sub( b3Floor( b3Sub( pos, b3Vec3Of( 1.0f ) ) ), pos );

	b3VoxelNode* nodeStack[B3_MAX_TREE_HEIGHT];
	memset( nodeStack, 0, sizeof( nodeStack ) );
	nodeStack[shape->treeHeight] = (b3VoxelNode*)( (uint8_t*)shape + shape->nodeOffset );

	float dist = 0.0f;
	int height = shape->treeHeight;
	for ( int i = 0; i < 256; i++ )
	{
		// Descend tree until we find leaf, or the node is empty at the current position
		uint32_t childBitIndex = getChildBitIndex( pos, height ) ^ mirrorMask;
		while ( height > 0 && hasChild( nodeStack[height]->occupancy, childBitIndex ) )
		{
			uint32_t childIndex = getChildIndex( nodeStack[height]->occupancy, childBitIndex );
			uint32_t nodeOffset = nodeStack[height]->childrenOffset + childIndex * sizeof( b3VoxelNode );
			nodeStack[--height] = (b3VoxelNode*)( (uint8_t*)shape + shape->nodeOffset + nodeOffset );

			childBitIndex = getChildBitIndex( pos, height ) ^ mirrorMask;
		}
		if ( height == 0 && hasChild( nodeStack[height]->occupancy, childBitIndex ) )
		{
			// get the voxel index
			uint32_t childIndex = getChildIndex( nodeStack[height]->occupancy, childBitIndex );
			uint32_t voxelOffset = nodeStack[height]->childrenOffset + childIndex * sizeof( b3VoxelAttrs );
			b3VoxelAttrs* attrs = (b3VoxelAttrs*)( (uint8_t*)shape + shape->voxelOffset + voxelOffset );

			// set final hit properties
			float tmax = b3MinFloat( b3MinFloat( sideDist.x, sideDist.y ), sideDist.z );
			output->point = b3Select( flipMask, b3Sub( treeScale, pos ), pos );
			b3Vec3i sideMask = { tmax >= sideDist.x, tmax >= sideDist.y, tmax >= sideDist.z };
			output->normal = b3Select( sideMask, b3Neg( b3Sign( dir ) ), b3Vec3_zero );
			output->materialIndex = attrs->matIndex;
			output->hit = true;

			return dist;
		}

		// if the current 2x2x2 subregion is empty, we can coalesce the region,
		// and step ahead by double the distance.
		uint32_t subCubeShift = ( childBitIndex & 0x2A );
		bool isEmpty = ( ( nodeStack[height]->occupancy >> subCubeShift ) & 0x00330033 ) == 0;
		uint32_t offset = height * 2 + ( isEmpty ? 1 : 0 );

		// Compute DDA distance to cell boundary, and step forward
		int scale = 1 << offset;
		b3Vec3i cellMin = b3And( b3ToVec3i( pos ), b3Vec3iOf( 0xFFFFFFFF << offset ) );
		sideDist = b3Mul( b3Sub( b3FromVec3i( cellMin ), origin ), invDir );
		dist = b3MinFloat( b3MinFloat( sideDist.x, sideDist.y ), sideDist.z );

		b3Vec3i sideMask = { sideDist.x != dist, sideDist.y != dist, sideDist.z != dist };
		b3Vec3 neighborMax = b3FromVec3i( b3Addi( cellMin, b3MulSVi( scale, sideMask ) ) );
		pos = b3Min( b3Sub( origin, b3MulSV( dist, absDir ) ), b3Sub( neighborMax, b3Vec3Of( 0.0001f ) ) );

		// stop if we exit the object bounds
		if ( pos.x < exitBounds.x || pos.y < exitBounds.y || pos.z < exitBounds.z || dist > t )
			break;

		// find the most significant bit that doesn't match between the new pos
		// and the old pos. This is the depth of the common ancestor node we need to return to
		b3Vec3i diffPos = b3Xor( b3ToVec3i( pos ), cellMin );
		int diffHeight = msb_32( diffPos.x | diffPos.y | diffPos.z ) / 2;

		height = b3MaxInt( height, diffHeight );
	}

	return -1.0f;
}

b3CastOutput b3RayCastVoxels( const b3Voxels* shape, const b3RayCastInput* input )
{
	B3_ASSERT( b3IsValidRay( input ) );
	b3CastOutput output = { 0 };

	// convert the ray cast input into the local scale of the voxel grid
	b3Vec3 localOrigin = b3MulSV( 1.0f / shape->scale, input->origin );
	b3Vec3 localTranslation = b3MulSV( 1.0f / shape->scale, input->translation );

	float length;
	b3Vec3 dir = b3GetLengthAndNormalize( &length, localTranslation );
	if ( length == 0.0f )
	{
		// zero length ray, perform point query
		b3VoxelNode* node = (b3VoxelNode*)( (uint8_t*)shape->data + shape->data->nodeOffset );
		uint64_t code = b3EncodeVoxel( (uint32_t)localOrigin.x, (uint32_t)localOrigin.y, (uint32_t)localOrigin.z );
		for ( int i = shape->data->treeHeight; i > 0; i-- )
		{
			uint32_t bitIndex = ( code >> ( i * 6 ) ) & 0x3F;
			if ( !( node->occupancy & ( 1ULL << bitIndex ) ) )
				return output; // no intersection

			uint32_t childIndex = popcount_64( node->occupancy & ( ( 1ULL << bitIndex ) - 1 ) );
			node =
				(b3VoxelNode*)( (uint8_t*)shape->data + shape->data->nodeOffset + node->childrenOffset ) + childIndex;
		}

		uint32_t bitIndex = code & 0x3F;
		if ( !( node->occupancy & ( 1ULL << bitIndex ) ) )
			return output; // no intersection

		uint32_t childIndex = popcount_64( node->occupancy & ( ( 1ULL << bitIndex ) - 1 ) );
		b3VoxelAttrs* attrs = (b3VoxelAttrs*)( (uint8_t*)shape->data + shape->data->voxelOffset ) + childIndex;

		output.point = input->origin;
		output.materialIndex = attrs->matIndex;
		output.hit = true;
		return output;
	}

	float localMaxRayDist = b3Length( localTranslation );
	float maxDist = input->maxFraction * localMaxRayDist;
	b3Vec3 invDir = (b3Vec3){ 1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z };

	// intersect the ray with the voxel grid's local AABB to determine the entry point for the ray marcher.
	// if the ray misses, or the hit is beyond the maximum distance, early out with no hit.
	float boxDist = rayBoxIntersect( localOrigin, invDir, shape->data->bounds );
	if ( boxDist > maxDist )
		return output;

	b3Vec3 entryPoint = b3Add( localOrigin, b3MulSV( boxDist, dir ) );
	float marchDist = rayMarchVoxels( &output, shape->data, entryPoint, dir, maxDist - boxDist );
	if ( !output.hit )
		return output;

	output.fraction = ( boxDist + marchDist ) / localMaxRayDist;
	output.point = b3MulSV( shape->scale, output.point );
	return output;
}

b3CastOutput b3ShapeCastVoxels( const b3Voxels* shape, const b3ShapeCastInput* input )
{
	// TODO: implement
	B3_UNUSED( shape );
	B3_UNUSED( input );
	b3Log( "b3ShapeCastVoxels: not implemented\n" );

	b3CastOutput output = { 0 };
	return output;
}

int b3CollideMoverAndVoxels( b3PlaneResult* results, int capacity, const b3Voxels* shape, const b3Capsule* mover )
{
	// TODO: implement
	B3_UNUSED( results );
	B3_UNUSED( capacity );
	B3_UNUSED( shape );
	B3_UNUSED( mover );
	b3Log( "b3CollideMoverAndVoxels: not implemented\n" );
	return 0;
}

float b3ComputeVoxelProjectedArea( const b3Voxels* shape, b3Vec3 direction )
{
	b3Vec3 scaledProjections = b3MulSV( shape->scale * shape->scale, shape->data->projectedArea );

	// elipsoid approximation. Computing the full projected surface area of the voxel grid
	// would be far too expensive to run in real-time, so we approximate it by interpolating
	// between the projected areas along each axis.
	float x = scaledProjections.x * direction.x;
	float y = scaledProjections.y * direction.y;
	float z = scaledProjections.z * direction.z;
	return sqrtf( x * x + y * y + z * z );
}

// Voxel iterators

void b3IterateVoxels( const b3VoxelData* voxels, b3VoxelIteratorFcn* fcn, void* context )
{
#define filter( occupancy, pos, height ) ( occupancy )
#define onVoxel( pos, index )                                                                                          \
	if ( !fcn( pos, index, context ) )                                                                                 \
		return;

	B3_VOXEL_TREE_NAV( voxels, filter, onVoxel );

#undef filter
#undef onVoxel
}

void b3QueryVoxels( const b3VoxelData* voxels, b3AABB query, b3VoxelIteratorFcn* fcn, void* context )
{
	// define the bounds in voxel coordinates
	b3AABB q = computeVoxelBounds( voxels, query.lowerBound, query.upperBound );
	if ( q.lowerBound.x >= q.upperBound.x || q.lowerBound.y >= q.upperBound.y || q.lowerBound.z >= q.upperBound.z )
		return; // no voxels in the query bounds

	b3Vec3i lower = { (int)q.lowerBound.x, (int)q.lowerBound.y, (int)q.lowerBound.z };
	b3Vec3i upper = { (int)q.upperBound.x - 1, (int)q.upperBound.y - 1, (int)q.upperBound.z - 1 };

	// iterate over the voxels, filtering the occupancy based on the query bounds
#define filter( occupancy, pos, height ) filterOccupancy( occupancy, pos, lower, upper, height )
#define onVoxel( pos, index )                                                                                          \
	if ( !fcn( pos, index, context ) )                                                                                 \
		return;

	B3_VOXEL_TREE_NAV( voxels, filter, onVoxel );

#undef filter
#undef onVoxel
}
