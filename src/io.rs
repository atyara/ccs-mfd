//! Binary trajectory, CSV tables, minimal JSON writer.
//!
//! Trajectory format (`traj.bin`, little endian):
//! ```text
//! "MFDTRJ03"            8 bytes magic
//! n_sel: u32            number of stored particles
//! lbox: [f32; 3]        initial box
//! ids:   [u32; n_sel]   particle ids (ascending)
//! types: [u8;  n_sel]
//! tags:  [u8;  n_sel]   molecule tag (builder::tag)
//! mols:  [u32; n_sel]   molecule index
//! frames: { step: u64, lbox: [f32; 3], pos: [f32; 3 * n_sel] } ...
//! ```
//! (Version 02 had no per-frame box; the box only changes under a barostat.)

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::system::{SystemSpec, Topology};

/// Read a saved configuration for a new trajectory. MFDTRJ03 stores no
/// velocities, thermostat state or pending box update. The caller must rebuild
/// the original topology, including the initial box, before loading a frame.
pub fn load_branch_frame(path: &Path, step: u64, spec: &mut SystemSpec) -> io::Result<()> {
    read_branch_frame(&mut BufReader::new(File::open(path)?), step, spec)
}

fn read_branch_frame(r: &mut (impl Read + Seek), step: u64, spec: &mut SystemSpec) -> io::Result<()> {
    fn bytes<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
        let mut buf = [0; N];
        r.read_exact(&mut buf)?;
        Ok(buf)
    }
    fn xyz(r: &mut impl Read) -> io::Result<[f32; 3]> {
        Ok([f32::from_le_bytes(bytes(r)?), f32::from_le_bytes(bytes(r)?), f32::from_le_bytes(bytes(r)?)])
    }
    let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidData, msg.to_owned());
    let size = r.seek(SeekFrom::End(0))?;
    r.rewind()?;
    if &bytes::<8>(r)? != b"MFDTRJ03" {
        return Err(invalid("expected an MFDTRJ03 trajectory"));
    }
    let n = u32::from_le_bytes(bytes(r)?);
    if n as usize != spec.n() {
        return Err(invalid("need all beads of the original system, including all water (--water-stride 1)"));
    }
    if xyz(r)? != spec.lbox {
        return Err(invalid("initial box differs from the original system"));
    }
    for id in 0..n {
        if u32::from_le_bytes(bytes(r)?) != id {
            return Err(invalid("expected consecutive particle IDs in ascending order"));
        }
    }
    for &t in &spec.ptype {
        if i32::from(bytes::<1>(r)?[0]) != t {
            return Err(invalid("particle types differ (check --seed and original composition)"));
        }
    }
    for &m in &spec.topo.mol_of {
        if u32::from(bytes::<1>(r)?[0]) != spec.topo.mol_tag[m as usize] {
            return Err(invalid("molecule tags differ"));
        }
    }
    for &m in &spec.topo.mol_of {
        if u32::from_le_bytes(bytes(r)?) != m {
            return Err(invalid("molecule IDs differ"));
        }
    }
    let header = 24 + 10 * u64::from(n);
    let stride = 20 + 12 * u64::from(n);
    if size <= header || (size - header) % stride != 0 {
        return Err(invalid("empty or incomplete trajectory"));
    }
    // Seek over positions of unrelated frames. The last interval may be shorter.
    let mut previous = None;
    for offset in (header..size).step_by(stride as usize) {
        r.seek(SeekFrom::Start(offset))?;
        let saved = u64::from_le_bytes(bytes(r)?);
        if previous.map_or(saved != 0, |p| saved <= p) {
            return Err(invalid("frame steps must start at zero and increase"));
        }
        previous = Some(saved);
        let lbox = xyz(r)?;
        if saved == 0 && lbox != spec.lbox {
            return Err(invalid("frame zero differs from the header box"));
        }
        if saved > step {
            break;
        }
        if saved != step {
            continue;
        }
        if lbox.iter().any(|&l| !l.is_finite() || l < 3.0) || lbox.iter().product::<f32>() > i32::MAX as f32 {
            return Err(invalid("invalid frame box"));
        }
        let mut pos = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let p = xyz(r)?;
            if (0..3).any(|d| !(0.0..lbox[d]).contains(&p[d])) {
                return Err(invalid("non-finite or out-of-box particle position"));
            }
            pos.push(p);
        }
        spec.lbox = lbox;
        spec.pos = pos;
        return Ok(());
    }
    Err(invalid(&format!("no stored frame at --branch-step {step}")))
}

pub struct TrajectoryWriter {
    w: BufWriter<File>,
    ids: Vec<u32>,
    buf: Vec<u8>,
}

impl TrajectoryWriter {
    pub fn create(path: &Path, lbox: [f32; 3], ids: Vec<u32>, types_by_id: &[i32], topo: &Topology) -> std::io::Result<Self> {
        let mut w = BufWriter::with_capacity(1 << 22, File::create(path)?);
        w.write_all(b"MFDTRJ03")?;
        w.write_all(&(ids.len() as u32).to_le_bytes())?;
        for l in lbox {
            w.write_all(&l.to_le_bytes())?;
        }
        for &i in &ids {
            w.write_all(&i.to_le_bytes())?;
        }
        let types: Vec<u8> = ids.iter().map(|&i| types_by_id[i as usize] as u8).collect();
        w.write_all(&types)?;
        let tags: Vec<u8> = ids.iter().map(|&i| topo.mol_tag[topo.mol_of[i as usize] as usize] as u8).collect();
        w.write_all(&tags)?;
        for &i in &ids {
            w.write_all(&topo.mol_of[i as usize].to_le_bytes())?;
        }
        Ok(TrajectoryWriter { w, ids, buf: Vec::new() })
    }

    pub fn write_frame(&mut self, step: u64, lbox: [f32; 3], pos_by_id: &[[f32; 3]]) -> std::io::Result<()> {
        self.buf.clear();
        self.buf.extend_from_slice(&step.to_le_bytes());
        for l in lbox {
            self.buf.extend_from_slice(&l.to_le_bytes());
        }
        for &i in &self.ids {
            for c in pos_by_id[i as usize] {
                self.buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        self.w.write_all(&self.buf)?;
        self.w.flush()
    }
}

/// Full configuration of the last step (`final.bin`, little endian):
/// `"MFDFIN01"`, n: u32, step: u64, lbox: [f32; 3], types: [u8; n], tags: [u8; n],
/// positions: [f32; 3n] (id order).
pub fn write_final(path: &Path, step: u64, lbox: [f32; 3], types: &[i32], topo: &Topology, pos: &[[f32; 3]]) -> std::io::Result<()> {
    let n = pos.len();
    let mut buf = Vec::with_capacity(32 + 14 * n);
    buf.extend_from_slice(b"MFDFIN01");
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    buf.extend_from_slice(&step.to_le_bytes());
    for l in lbox {
        buf.extend_from_slice(&l.to_le_bytes());
    }
    buf.extend(types.iter().map(|&t| t as u8));
    buf.extend((0..n).map(|i| topo.mol_tag[topo.mol_of[i] as usize] as u8));
    for p in pos {
        for c in p {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }
    std::fs::write(path, buf)
}

/// Simple CSV writer with a header line.
pub struct Csv {
    w: BufWriter<File>,
}

impl Csv {
    pub fn create(path: &Path, header: &[&str]) -> std::io::Result<Self> {
        let mut w = BufWriter::new(File::create(path)?);
        writeln!(w, "{}", header.join(","))?;
        Ok(Csv { w })
    }

    pub fn row(&mut self, vals: &[f64]) -> std::io::Result<()> {
        let s: Vec<String> = vals.iter().map(|v| format!("{v:.6}")).collect();
        writeln!(self.w, "{}", s.join(","))?;
        self.w.flush()
    }
}

/// Tiny JSON builder (flat objects with numbers, strings, arrays).
#[derive(Default)]
pub struct Json {
    parts: Vec<String>,
}

impl Json {
    pub fn num(mut self, k: &str, v: f64) -> Self {
        self.parts.push(format!("\"{k}\": {}", fmt_num(v)));
        self
    }
    pub fn str(mut self, k: &str, v: &str) -> Self {
        self.parts.push(format!("\"{k}\": \"{}\"", v.replace('\\', "\\\\").replace('"', "\\\"")));
        self
    }
    pub fn nums(mut self, k: &str, v: &[f64]) -> Self {
        let s: Vec<String> = v.iter().map(|x| fmt_num(*x)).collect();
        self.parts.push(format!("\"{k}\": [{}]", s.join(", ")));
        self
    }
    pub fn strs(mut self, k: &str, v: &[String]) -> Self {
        let s: Vec<String> = v.iter().map(|x| format!("\"{x}\"")).collect();
        self.parts.push(format!("\"{k}\": [{}]", s.join(", ")));
        self
    }
    pub fn raw(mut self, k: &str, v: &str) -> Self {
        self.parts.push(format!("\"{k}\": {v}"));
        self
    }
    pub fn build(self) -> String {
        format!("{{\n  {}\n}}\n", self.parts.join(",\n  "))
    }
}

fn fmt_num(v: f64) -> String {
    if v.is_finite() {
        if v == v.trunc() && v.abs() < 1e15 { format!("{}", v as i64) } else { format!("{v}") }
    } else {
        "null".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn example() -> (SystemSpec, Vec<u8>) {
        let spec = SystemSpec {
            lbox: [8.0; 3],
            pos: vec![[0.0; 3]; 2],
            ptype: vec![3, 5],
            topo: Topology { mol_tag: vec![1, 2], mol_of: vec![0, 1], ..Topology::default() },
        };
        let mut data = b"MFDTRJ03".to_vec();
        data.extend(2u32.to_le_bytes());
        data.extend(spec.lbox.into_iter().flat_map(f32::to_le_bytes));
        data.extend([0u32, 1].into_iter().flat_map(u32::to_le_bytes));
        data.extend([3, 5, 1, 2]);
        data.extend([0u32, 1].into_iter().flat_map(u32::to_le_bytes));
        for (step, lengths) in [(0u64, spec.lbox), (6000, [9.0, 9.0, 6.0])] {
            data.extend(step.to_le_bytes());
            data.extend(lengths.into_iter().flat_map(f32::to_le_bytes));
            data.extend([1., 2., 3., 4., 5., 0.].into_iter().flat_map(f32::to_le_bytes));
        }
        (spec, data)
    }

    #[test]
    fn branch_loads_only_the_requested_frame_and_box() {
        let (mut spec, data) = example();
        let mut r = Cursor::new(data);
        assert!(read_branch_frame(&mut r, 5999, &mut spec).is_err());
        read_branch_frame(&mut r, 6000, &mut spec).unwrap();
        assert_eq!(spec.lbox, [9.0, 9.0, 6.0]);
        assert_eq!(spec.pos, [[1., 2., 3.], [4., 5., 0.]]);
    }

    #[test]
    fn branch_rejects_mismatches_and_partial_or_invalid_frames() {
        let (mut spec, data) = example();
        // Magic, bead count, initial box, IDs, types, tags, molecule IDs and first step.
        for index in [7, 8, 12, 24, 32, 34, 36, 44] {
            let mut bad = data.clone();
            bad[index] ^= 1;
            assert!(read_branch_frame(&mut Cursor::new(bad), 6000, &mut spec).is_err(), "byte {index}");
        }
        let mut truncated = Cursor::new(&data[..data.len() - 1]);
        assert!(read_branch_frame(&mut truncated, 0, &mut spec).is_err());
        for (at, v) in [(96, 0.0), (108, f32::NAN), (108, 9.0)] {
            let mut bad = data.clone();
            bad[at..at + 4].copy_from_slice(&v.to_le_bytes());
            assert!(read_branch_frame(&mut Cursor::new(bad), 6000, &mut spec).is_err());
        }
        assert_eq!(spec.lbox, [8.0; 3]);
        assert_eq!(spec.pos, [[0.0; 3]; 2]);
    }
}
