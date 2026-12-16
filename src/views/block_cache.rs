//! Keeps recently read parts of annotation files in memory. The graph viewers read an indexed
//! file one index chunk at a time as the reader moves along the sequence, so the chunks around
//! them are asked for again and again. Underneath, neighboring chunks fall in the same
//! compressed blocks, and in the browser each block is a network request.

use std::{
    collections::VecDeque,
    io::{self, Read, Seek, SeekFrom},
    sync::{Arc, LazyLock, Mutex},
};

use gen_core::Sha256Hash;

/// Matches the browser's range request size, so one block costs one request.
const BLOCK_BYTES: u64 = 256 * 1024;

/// A bounded cache of byte strings that drops the least recently used.
pub(crate) struct RecentBytes<K> {
    /// Least recently used first.
    entries: Mutex<VecDeque<(K, Arc<Vec<u8>>)>>,
    capacity: usize,
}

impl<K: PartialEq> RecentBytes<K> {
    pub const fn new(capacity: usize) -> Self {
        Self {
            entries: Mutex::new(VecDeque::new()),
            capacity,
        }
    }

    pub fn get(&self, key: &K) -> Option<Arc<Vec<u8>>> {
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let found = entries.iter().position(|(cached, _)| cached == key)?;
        let entry = entries.remove(found)?;
        let bytes = Arc::clone(&entry.1);
        entries.push_back(entry);
        Some(bytes)
    }

    pub fn insert(&self, key: K, bytes: Arc<Vec<u8>>) {
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if entries.len() >= self.capacity {
            entries.pop_front();
        }
        entries.push_back((key, bytes));
    }
}

/// Compressed blocks across all assets, 8 MiB in total.
static BLOCKS: LazyLock<RecentBytes<(Sha256Hash, u64)>> = LazyLock::new(|| RecentBytes::new(32));

/// Reads an asset in whole blocks, serving repeats from memory. The checksum identifies the
/// content, so readers of the same asset share blocks.
pub(crate) struct CachedBlockReader<R> {
    inner: R,
    checksum: Sha256Hash,
    position: u64,
}

impl<R: Read + Seek> CachedBlockReader<R> {
    pub fn new(inner: R, checksum: Sha256Hash) -> Self {
        Self {
            inner,
            checksum,
            position: 0,
        }
    }

    fn block(&mut self, index: u64) -> io::Result<Arc<Vec<u8>>> {
        let key = (self.checksum, index);
        if let Some(block) = BLOCKS.get(&key) {
            return Ok(block);
        }
        self.inner.seek(SeekFrom::Start(index * BLOCK_BYTES))?;
        let mut bytes = Vec::new();
        (&mut self.inner)
            .take(BLOCK_BYTES)
            .read_to_end(&mut bytes)?;
        let block = Arc::new(bytes);
        BLOCKS.insert(key, Arc::clone(&block));
        Ok(block)
    }
}

impl<R: Read + Seek> Read for CachedBlockReader<R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let block = self.block(self.position / BLOCK_BYTES)?;
        let offset = (self.position % BLOCK_BYTES) as usize;
        let Some(available) = block.get(offset..) else {
            return Ok(0);
        };
        let count = available.len().min(output.len());
        output[..count].copy_from_slice(&available[..count]);
        self.position += count as u64;
        Ok(count)
    }
}

impl<R: Read + Seek> Seek for CachedBlockReader<R> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.position = match position {
            SeekFrom::Start(offset) => offset,
            SeekFrom::Current(offset) => self
                .position
                .checked_add_signed(offset)
                .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?,
            SeekFrom::End(_) => self.inner.seek(position)?,
        };
        Ok(self.position)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Read as _, Seek as _, SeekFrom};

    use gen_core::Sha256Hash;

    use super::{BLOCK_BYTES, CachedBlockReader};

    #[test]
    fn test_reads_across_blocks_and_serves_repeats_from_memory() {
        let content: Vec<u8> = (0..BLOCK_BYTES + 100)
            .map(|index| (index % 251) as u8)
            .collect();
        let checksum = Sha256Hash([7; 32]);
        let mut first = CachedBlockReader::new(Cursor::new(content.clone()), checksum);
        let mut read = Vec::new();
        first
            .read_to_end(&mut read)
            .expect("should read the whole asset");
        assert_eq!(read, content);

        // A second reader over nothing can only answer from the cache.
        let mut second = CachedBlockReader::new(Cursor::new(Vec::new()), checksum);
        second
            .seek(SeekFrom::Start(BLOCK_BYTES - 2))
            .expect("should seek");
        let mut across = [0; 4];
        second
            .read_exact(&mut across)
            .expect("should read from cached blocks");
        let start = (BLOCK_BYTES - 2) as usize;
        assert_eq!(across, content[start..start + 4]);
    }
}
