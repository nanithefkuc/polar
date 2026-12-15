//! End-to-end consumer ergonomics example for `polar` (`polar-codes`).
//!
//! Demonstrates static GA polar coding, recursive Plotkin systematic encoding,
//! CA-SCL list decoding through a consumer-owned `PolarSoftDecoder` adapter
//! trait, PAC precoded polar decoding, 5G NR DCI and Uplink PC-Polar with
//! 2-round IR HARQ combining, and prepared serial / parallel batch decoding.
#![forbid(unsafe_code)]

use fgf::Elem;
use linear_code::code::{Code, Dimension, Encoder as LinearEncoder, Gf1, Membership, Syndrome};
use polar::code::{PolarCode, PolarPresentation, bits_to_word_into, word_to_bits_into};
use polar::construction::{FrozenSet, gaussian_approximation, reed_muller};
use polar::crc::{Crc, CrcPlan, CrcPolicy, InputInterleaver};
use polar::decode::{
    BatchScWorkspaces, BatchSclWorkspaces, Outcome, OuterCheckStatus, Report, ScDecoder,
    ScWorkspace, SclDecoder, SclWorkspace, decode_sc_batch_into, decode_scl_batch_into,
};
#[cfg(feature = "parallel")]
use polar::decode::{decode_sc_batch_par_into, decode_scl_batch_par_into};
use polar::encode::{Encoder, SystematicEncoder, extract_info_bits_into};
use polar::error::Error;
use polar::nr::NrPlan;
use polar::precode::{DEFAULT_DEPENDENCY_LIMIT, Pac};
use polar::rate::{Harq, RatePlan, dematch_into, transmit_bits_into};
use ratematch::schedule::Shortening;
use sc_engine::{Rule, Traversal};
use softmetric::channel::awgn_llr_into;
use softmetric::llr::Llr;

trait PolarSoftDecoder<L: Llr> {
    type Workspace;

    fn alloc_workspace(&self) -> Result<Self::Workspace, Error>;

    fn decode_frame_into(
        &self,
        channel: &[L],
        crc: Option<&CrcPlan>,
        workspace: &mut Self::Workspace,
        out_u: &mut [u8],
    ) -> Result<Outcome<Report>, Error>;
}

impl<C: PolarPresentation, L: Llr> PolarSoftDecoder<L> for ScDecoder<'_, C> {
    type Workspace = ScWorkspace<L>;

    fn alloc_workspace(&self) -> Result<Self::Workspace, Error> {
        self.workspace::<L>()
    }

    fn decode_frame_into(
        &self,
        channel: &[L],
        _crc: Option<&CrcPlan>,
        workspace: &mut Self::Workspace,
        out_u: &mut [u8],
    ) -> Result<Outcome<Report>, Error> {
        self.decode_into(channel, workspace, out_u)
    }
}

impl<C: PolarPresentation, L: Llr> PolarSoftDecoder<L> for SclDecoder<'_, C> {
    type Workspace = SclWorkspace<L>;

    fn alloc_workspace(&self) -> Result<Self::Workspace, Error> {
        self.workspace::<L>()
    }

    fn decode_frame_into(
        &self,
        channel: &[L],
        crc: Option<&CrcPlan>,
        workspace: &mut Self::Workspace,
        out_u: &mut [u8],
    ) -> Result<Outcome<Report>, Error> {
        match crc {
            Some(plan) => self.decode_crc_into(channel, plan, workspace, out_u),
            None => self.decode_into(channel, workspace, out_u),
        }
    }
}

fn decode_verified_info<C: PolarPresentation, D: PolarSoftDecoder<f32>>(
    code: &C,
    decoder: &D,
    channel: &[f32],
    crc: Option<&CrcPlan>,
    out_msg: &mut [u8],
) -> Result<Report, Error> {
    let mut dec_ws = decoder.alloc_workspace()?;
    let mut u_hat = vec![0u8; channel.len()];
    let outcome = decoder.decode_frame_into(channel, crc, &mut dec_ws, &mut u_hat)?;
    assert!(outcome.is_verified(), "expected verified decoding outcome");
    let mut enc_ws = Encoder::new(code).workspace()?;
    extract_info_bits_into(code, &u_hat, out_msg, &mut enc_ws)?;
    Ok(outcome.into_inner())
}

fn bpsk_samples(bits: &[u8], flip_indices: &[usize]) -> Vec<f32> {
    let mut samples: Vec<f32> = bits
        .iter()
        .map(|&b| if b == 0 { 1.0f32 } else { -1.0f32 })
        .collect();
    for &idx in flip_indices {
        samples[idx] = if bits[idx] == 0 { -0.15 } else { 0.15 };
    }
    samples
}

fn run_static_ga_and_systematic() -> Result<(PolarCode, Vec<f32>), Error> {
    let ga_order = gaussian_approximation(64, 4.0)?;
    let frozen = FrozenSet::from_order(&ga_order, 32)?;
    let code = PolarCode::from_frozen_set(&frozen)?;
    assert_eq!(Code::length(&code), 64);
    assert_eq!(Dimension::dimension(&code), 32);

    // 1. Non-systematic encode + SC Exact decode via consumer trait.
    let enc = Encoder::new(&code);
    let mut enc_ws = enc.workspace()?;
    let msg: Vec<u8> = (0usize..32)
        .map(|i| u8::from((i * 5 + 1).is_multiple_of(3)))
        .collect();
    let mut cw = vec![0u8; 64];
    enc.encode_bits_into(&msg, &mut cw, &mut enc_ws)?;

    let mut chk_ws = code.membership_workspace()?;
    let mut cw_word = vec![Elem::<Gf1>::ZERO; 64];
    bits_to_word_into(&cw, &mut cw_word)?;
    assert!(code.contains(&cw_word, &mut chk_ws)?);
    let mut syn_word = vec![Elem::<Gf1>::ONE; Syndrome::check_count(&code)];
    code.syndrome_into(&cw_word, &mut syn_word, &mut chk_ws)?;
    assert!(syn_word.iter().all(|e| *e == Elem::<Gf1>::ZERO));

    let samples = bpsk_samples(&cw, &[11, 45]);
    let mut llrs = vec![0.0f32; 64];
    awgn_llr_into(&samples, 0.35, &mut llrs);

    let sc_dec = ScDecoder::new(&code, Rule::Exact, Traversal::Fast)?;
    let mut rec_msg = vec![0u8; 32];
    let sc_rep = decode_verified_info(&code, &sc_dec, &llrs, None, &mut rec_msg)?;
    assert_eq!(rec_msg, msg);
    assert_eq!(sc_rep.outer_check, OuterCheckStatus::NotRequested);

    // 2. Recursive Plotkin systematic encoding on the same static GA PolarCode.
    let sys_enc = SystematicEncoder::new(&code)?;
    let mut sys_ws = LinearEncoder::encoder_workspace(&sys_enc)?;
    let mut msg_word = vec![Elem::<Gf1>::ZERO; 32];
    bits_to_word_into(&msg, &mut msg_word)?;
    let mut sys_word = vec![Elem::<Gf1>::ZERO; 64];
    LinearEncoder::encode_into(&sys_enc, &msg_word, &mut sys_word, &mut sys_ws)?;
    assert!(code.contains(&sys_word, &mut chk_ws)?);

    let mut sys_cw = vec![0u8; 64];
    word_to_bits_into(&sys_word, &mut sys_cw);
    for (j, &coord) in code.free_indices().iter().enumerate() {
        assert_eq!(sys_cw[coord as usize], msg[j]);
    }
    let mut sys_rec = vec![0u8; 32];
    sys_enc.extract_info_bits_into(&sys_cw, &mut sys_rec)?;
    assert_eq!(sys_rec, msg);

    println!(
        "1. GA Polar + Systematic: N={}, K={}, SC surviving_paths={}",
        Code::length(&code),
        Dimension::dimension(&code),
        sc_rep.surviving_paths,
    );

    Ok((code, llrs))
}

fn run_ca_scl_and_pac(code: &PolarCode) -> Result<(CrcPlan, Vec<f32>), Error> {
    // 3. CA-SCL (N=64, K=32, A=16 payload + CRC-16-CCITT).
    let crc_plan = CrcPlan::new(
        Crc::crc16_ccitt(),
        InputInterleaver::identity(32)?,
        CrcPolicy::PostList,
    )?;
    let mut crc_ws = crc_plan.workspace()?;
    let payload: Vec<u8> = (0usize..16)
        .map(|i| u8::from((i * 3 + 2).is_multiple_of(4)))
        .collect();
    let mut msg_k = vec![0u8; 32];
    crc_plan.encode_into(&payload, &mut msg_k, &mut crc_ws)?;

    let enc = Encoder::new(code);
    let mut enc_ws = enc.workspace()?;
    let mut cw = vec![0u8; 64];
    enc.encode_bits_into(&msg_k, &mut cw, &mut enc_ws)?;

    let samples = bpsk_samples(&cw, &[18, 39, 53]);
    let mut llrs = vec![0.0f32; 64];
    awgn_llr_into(&samples, 0.35, &mut llrs);

    let scl_dec = SclDecoder::new(code, 8, Rule::Exact, Traversal::Fast)?;
    let mut rec_k = vec![0u8; 32];
    let scl_rep = decode_verified_info(code, &scl_dec, &llrs, Some(&crc_plan), &mut rec_k)?;
    assert_eq!(scl_rep.outer_check, OuterCheckStatus::Passed);
    let mut rec_payload = vec![0u8; 16];
    crc_plan.extract_payload_into(&rec_k, &mut rec_payload, &mut crc_ws);
    assert_eq!(rec_payload, payload);

    // 4. PAC (N=32, K=16, RM(2, 5)) under SCL.
    let rm_frozen = reed_muller(2, 5)?;
    let pac = Pac::new(&[1, 0, 1, 1, 0, 1, 1])?;
    let pac_code = PolarCode::from_pac(&rm_frozen, &pac, DEFAULT_DEPENDENCY_LIMIT)?;
    let pac_enc = Encoder::new(&pac_code);
    let mut pac_ews = pac_enc.workspace()?;
    let pac_msg: Vec<u8> = (0usize..16)
        .map(|i| u8::from(i.is_multiple_of(3)))
        .collect();
    let mut pac_cw = vec![0u8; 32];
    pac_enc.encode_bits_into(&pac_msg, &mut pac_cw, &mut pac_ews)?;

    let pac_samples = bpsk_samples(&pac_cw, &[7, 25]);
    let mut pac_llrs = vec![0.0f32; 32];
    awgn_llr_into(&pac_samples, 0.35, &mut pac_llrs);
    let pac_dec = SclDecoder::new(&pac_code, 8, Rule::Exact, Traversal::Fast)?;
    let mut pac_rec = vec![0u8; 16];
    let pac_rep = decode_verified_info(&pac_code, &pac_dec, &pac_llrs, None, &mut pac_rec)?;
    assert_eq!(pac_rec, pac_msg);

    println!(
        "2. CA-SCL & PAC: CA-SCL rank={}, PAC N={}, K={}, paths={}",
        scl_rep.selected_rank,
        Code::length(&pac_code),
        Dimension::dimension(&pac_code),
        pac_rep.surviving_paths,
    );

    Ok((crc_plan, llrs))
}

fn run_nr_harq() -> Result<(), Error> {
    // 5a. 5G NR Downlink DCI (A=16, E=120, rnti=0xCAFE) with 2-round IR HARQ.
    let dci = NrPlan::dci(16, 120, 0xCAFE)?;
    let dci_n = dci.parameters().mother_len();
    let dci_payload: Vec<u8> = (0usize..16)
        .map(|i| u8::from((i * 7 + 1).is_multiple_of(5)))
        .collect();
    let mut dci_cws = dci.crc_plan().workspace()?;
    let mut dci_ews = dci.encoder().workspace()?;
    let mut dci_sk = vec![0u8; dci.parameters().coded_len()];
    let mut dci_cw = vec![0u8; dci_n];
    let mut dci_tx = vec![0u8; 120];
    dci.encode_bits_into(
        &dci_payload,
        &mut dci_tx,
        &mut dci_cws,
        &mut dci_ews,
        &mut dci_sk,
        &mut dci_cw,
    )?;

    let dci_p1 = RatePlan::new(
        dci.code(),
        dci.rate_plan().schedule().window(0..32)?,
        Shortening::new(dci_n, &[])?,
    )?;
    let dci_p2 = RatePlan::new(
        dci.code(),
        dci.rate_plan().schedule().window(32..120)?,
        Shortening::new(dci_n, &[])?,
    )?;
    let mut dci_tx1 = vec![0u8; 32];
    let mut dci_tx2 = vec![0u8; 88];
    transmit_bits_into(&dci_p1, &dci_cw, &mut dci_tx1)?;
    transmit_bits_into(&dci_p2, &dci_cw, &mut dci_tx2)?;

    let dci_samples1 = bpsk_samples(&dci_tx1, &[3, 15, 27]);
    let dci_samples2 = bpsk_samples(&dci_tx2, &[14, 52]);
    let mut dci_rx1 = vec![0.0f32; 32];
    let mut dci_rx2 = vec![0.0f32; 88];
    awgn_llr_into(&dci_samples1, 0.49, &mut dci_rx1);
    awgn_llr_into(&dci_samples2, 0.25, &mut dci_rx2);

    // Round 1 alone leaves 96 coordinates punctured and fails CRC.
    let mut dci_dm1 = vec![0.0f32; dci_n];
    dematch_into(&dci_p1, &dci_rx1, &mut dci_dm1)?;
    let dci_scl = SclDecoder::new(dci.code(), 8, Rule::MinSum, Traversal::Fast)?;
    let mut dci_sws = dci_scl.workspace::<f32>()?;
    let mut dci_u = vec![0u8; dci_n];
    assert!(
        dci_scl
            .decode_checked_into(&dci_dm1, Some(dci.crc_plan()), &mut dci_sws, &mut dci_u)?
            .is_none()
    );

    let mut dci_harq = Harq::<f32>::new(dci.rate_plan())?;
    dci_harq.combine(&dci_p1, &dci_rx1)?;
    dci_harq.combine(&dci_p2, &dci_rx2)?;
    assert_eq!(dci_harq.rounds(), 2);

    let mut dci_rec_k = vec![0u8; dci.parameters().coded_len()];
    let dci_rep = decode_verified_info(
        dci.code(),
        &dci_scl,
        dci_harq.channel(),
        Some(dci.crc_plan()),
        &mut dci_rec_k,
    )?;
    let mut dci_rec_payload = vec![0u8; 16];
    dci.crc_plan()
        .extract_payload_into(&dci_rec_k, &mut dci_rec_payload, &mut dci_cws);
    assert_eq!(dci_rec_payload, dci_payload);

    // 5b. 5G NR Uplink PC-Polar (A=14, E=100, CRC-6 + 3 PC bits, I_BIL).
    let ul = NrPlan::uplink(14, 100)?;
    let ul_n = ul.parameters().mother_len();
    let ul_payload: Vec<u8> = (0usize..14)
        .map(|i| u8::from(i.is_multiple_of(2)))
        .collect();
    let mut ul_cws = ul.crc_plan().workspace()?;
    let mut ul_ews = ul.encoder().workspace()?;
    let mut ul_sk = vec![0u8; ul.parameters().coded_len()];
    let mut ul_cw = vec![0u8; ul_n];
    let mut ul_tx = vec![0u8; 100];
    ul.encode_bits_into(
        &ul_payload,
        &mut ul_tx,
        &mut ul_cws,
        &mut ul_ews,
        &mut ul_sk,
        &mut ul_cw,
    )?;

    let ul_p1 = RatePlan::new(
        ul.code(),
        ul.rate_plan().schedule().window(0..40)?,
        Shortening::new(ul_n, &[])?,
    )?;
    let mut ul_tx1 = vec![0u8; 40];
    transmit_bits_into(&ul_p1, &ul_cw, &mut ul_tx1)?;
    let ul_samples1 = bpsk_samples(&ul_tx1, &[4, 15, 29]);
    let ul_samples2 = bpsk_samples(&ul_tx, &[21, 77]);
    let mut ul_rx1 = vec![0.0f32; 40];
    let mut ul_rx2 = vec![0.0f32; 100];
    awgn_llr_into(&ul_samples1, 1.25, &mut ul_rx1);
    awgn_llr_into(&ul_samples2, 0.25, &mut ul_rx2);

    let mut ul_harq = Harq::<f32>::new(ul.rate_plan())?;
    ul_harq.combine(&ul_p1, &ul_rx1)?;
    ul_harq.combine(ul.rate_plan(), &ul_rx2)?;
    assert_eq!(ul_harq.rounds(), 2);

    let ul_scl = SclDecoder::new(ul.code(), 8, Rule::MinSum, Traversal::Fast)?;
    let mut ul_rec_k = vec![0u8; ul.parameters().coded_len()];
    let ul_rep = decode_verified_info(
        ul.code(),
        &ul_scl,
        ul_harq.channel(),
        Some(ul.crc_plan()),
        &mut ul_rec_k,
    )?;
    let mut ul_rec_payload = vec![0u8; 14];
    ul.crc_plan()
        .extract_payload_into(&ul_rec_k, &mut ul_rec_payload, &mut ul_cws);
    assert_eq!(ul_rec_payload, ul_payload);

    println!(
        "3. 5G NR HARQ: DCI(E={}, rounds={}, {:?}), Uplink PC(E={}, pc={}, {:?})",
        dci.parameters().tx_len(),
        dci_harq.rounds(),
        dci_rep.outer_check,
        ul.parameters().tx_len(),
        ul.pc_coords().len(),
        ul_rep.outer_check,
    );

    Ok(())
}

fn run_batch_decoding(
    code: &PolarCode,
    crc_plan: &CrcPlan,
    sc_llrs: &[f32],
    ca_llrs: &[f32],
) -> Result<(), Error> {
    let frames = 4usize;
    let n = Code::length(code);
    let mut batch_sc_ch = Vec::with_capacity(frames * n);
    let mut batch_ca_ch = Vec::with_capacity(frames * n);
    for _ in 0..frames {
        batch_sc_ch.extend_from_slice(sc_llrs);
        batch_ca_ch.extend_from_slice(ca_llrs);
    }

    let sc_dec = ScDecoder::new(code, Rule::Exact, Traversal::Fast)?;
    let scl_dec = SclDecoder::new(code, 8, Rule::Exact, Traversal::Fast)?;
    let mut sc_ws = BatchScWorkspaces::<f32>::new(&sc_dec, 4)?;
    let mut scl_ws = BatchSclWorkspaces::<f32>::new(&scl_dec, 4)?;

    let mut sc_out = vec![0u8; frames * n];
    let mut scl_out = vec![0u8; frames * n];
    let init_err = || Err(Error::InvalidBit { index: 0, value: 9 });
    let mut sc_res = vec![init_err(); frames];
    let mut scl_res = vec![init_err(); frames];

    decode_sc_batch_into(&sc_dec, &batch_sc_ch, &mut sc_ws, &mut sc_out, &mut sc_res);
    decode_scl_batch_into(
        &scl_dec,
        &batch_ca_ch,
        Some(crc_plan),
        &mut scl_ws,
        &mut scl_out,
        &mut scl_res,
    );
    assert!(
        sc_res
            .iter()
            .all(|r| r.as_ref().is_ok_and(Outcome::is_verified))
    );
    assert!(
        scl_res
            .iter()
            .all(|r| r.as_ref().is_ok_and(Outcome::is_verified))
    );

    #[cfg(feature = "parallel")]
    {
        let mut sc_par_out = vec![0u8; frames * n];
        let mut scl_par_out = vec![0u8; frames * n];
        let mut sc_par_res = vec![init_err(); frames];
        let mut scl_par_res = vec![init_err(); frames];

        decode_sc_batch_par_into(
            &sc_dec,
            &batch_sc_ch,
            &mut sc_ws,
            &mut sc_par_out,
            &mut sc_par_res,
        );
        decode_scl_batch_par_into(
            &scl_dec,
            &batch_ca_ch,
            Some(crc_plan),
            &mut scl_ws,
            &mut scl_par_out,
            &mut scl_par_res,
        );
        assert_eq!(sc_par_out, sc_out);
        assert_eq!(sc_par_res, sc_res);
        assert_eq!(scl_par_out, scl_out);
        assert_eq!(scl_par_res, scl_res);
    }

    println!("4. Batch decoding: frames={frames}, N={n}, all verified");
    Ok(())
}

fn main() -> Result<(), Error> {
    let (code, sc_llrs) = run_static_ga_and_systematic()?;
    let (crc_plan, ca_llrs) = run_ca_scl_and_pac(&code)?;
    run_nr_harq()?;
    run_batch_decoding(&code, &crc_plan, &sc_llrs, &ca_llrs)?;
    Ok(())
}
