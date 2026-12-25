#include <arpa/inet.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *send_cq;
    struct ibv_cq *recv_cq;
    struct ibv_qp *qp;
    struct ibv_mr *tx_mr;
    struct ibv_mr *rx_mr;
    uint8_t *tx_buf;
    uint8_t *rx_buf;
    size_t buf_bytes;
    int gid_idx;
    uint32_t local_psn;
    union ibv_gid local_gid;
    uint32_t peer_rkey;
    uint64_t peer_vaddr;
} CocoonRdma;

static int post_empty_recv(CocoonRdma *r) {
    struct ibv_recv_wr wr;
    struct ibv_recv_wr *bad = NULL;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = 1;
    wr.num_sge = 0;
    return ibv_post_recv(r->qp, &wr, &bad);
}

void *cocoon_rdma_open(const char *dev_name, int gid_idx, size_t buf_bytes) {
    int num_devs = 0;
    struct ibv_device **dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list || num_devs <= 0) {
        return NULL;
    }
    struct ibv_device *chosen = NULL;
    for (int i = 0; i < num_devs; i++) {
        const char *name = ibv_get_device_name(dev_list[i]);
        if (dev_name && dev_name[0] != '\0') {
            if (strcmp(name, dev_name) == 0) {
                chosen = dev_list[i];
                break;
            }
        } else {
            chosen = dev_list[i];
            break;
        }
    }
    if (!chosen) {
        ibv_free_device_list(dev_list);
        return NULL;
    }

    CocoonRdma *r = (CocoonRdma *)calloc(1, sizeof(CocoonRdma));
    if (!r) {
        ibv_free_device_list(dev_list);
        return NULL;
    }
    r->buf_bytes = buf_bytes;
    r->gid_idx = gid_idx;
    r->local_psn = 0x123456;

    r->ctx = ibv_open_device(chosen);
    ibv_free_device_list(dev_list);
    if (!r->ctx) goto fail;

    if (ibv_query_gid(r->ctx, 1, gid_idx, &r->local_gid) != 0) goto fail;

    r->pd = ibv_alloc_pd(r->ctx);
    if (!r->pd) goto fail;

    r->send_cq = ibv_create_cq(r->ctx, 32, NULL, NULL, 0);
    r->recv_cq = ibv_create_cq(r->ctx, 64, NULL, NULL, 0);
    if (!r->send_cq || !r->recv_cq) goto fail;

    if (posix_memalign((void **)&r->tx_buf, 4096, buf_bytes) != 0) goto fail;
    if (posix_memalign((void **)&r->rx_buf, 4096, buf_bytes) != 0) goto fail;
    memset(r->tx_buf, 0, buf_bytes);
    memset(r->rx_buf, 0, buf_bytes);

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    r->tx_mr = ibv_reg_mr(r->pd, r->tx_buf, buf_bytes, access);
    r->rx_mr = ibv_reg_mr(r->pd, r->rx_buf, buf_bytes, access);
    if (!r->tx_mr || !r->rx_mr) goto fail;

    struct ibv_qp_init_attr qia;
    memset(&qia, 0, sizeof(qia));
    qia.send_cq = r->send_cq;
    qia.recv_cq = r->recv_cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 16;
    qia.cap.max_recv_wr = 32;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 128;
    r->qp = ibv_create_qp(r->pd, &qia);
    if (!r->qp) goto fail;

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(r->qp, &attr,
                      IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        goto fail;
    }

    for (int i = 0; i < 16; i++) {
        if (post_empty_recv(r) != 0) goto fail;
    }
    return r;

fail:
    if (r->qp) ibv_destroy_qp(r->qp);
    if (r->rx_mr) ibv_dereg_mr(r->rx_mr);
    if (r->tx_mr) ibv_dereg_mr(r->tx_mr);
    free(r->rx_buf);
    free(r->tx_buf);
    if (r->recv_cq) ibv_destroy_cq(r->recv_cq);
    if (r->send_cq) ibv_destroy_cq(r->send_cq);
    if (r->pd) ibv_dealloc_pd(r->pd);
    if (r->ctx) ibv_close_device(r->ctx);
    free(r);
    return NULL;
}

void cocoon_rdma_local_info(
    void *handle,
    uint32_t *out_qpn,
    uint32_t *out_psn,
    uint32_t *out_rkey,
    uint64_t *out_vaddr,
    uint8_t *out_gid16
) {
    CocoonRdma *r = (CocoonRdma *)handle;
    *out_qpn = r->qp->qp_num;
    *out_psn = r->local_psn;
    *out_rkey = r->rx_mr->rkey;
    *out_vaddr = (uint64_t)(uintptr_t)r->rx_buf;
    memcpy(out_gid16, r->local_gid.raw, 16);
}

int cocoon_rdma_connect(
    void *handle,
    uint32_t peer_qpn,
    uint32_t peer_psn,
    uint32_t peer_rkey,
    uint64_t peer_vaddr,
    const uint8_t *peer_gid16
) {
    CocoonRdma *r = (CocoonRdma *)handle;
    r->peer_rkey = peer_rkey;
    r->peer_vaddr = peer_vaddr;

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.dest_qp_num = peer_qpn;
    attr.rq_psn = peer_psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.sgid_index = (uint8_t)r->gid_idx;
    attr.ah_attr.grh.hop_limit = 64;
    memcpy(attr.ah_attr.grh.dgid.raw, peer_gid16, 16);

    int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                   IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                   IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    if (ibv_modify_qp(r->qp, &attr, rtr_mask) != 0) {
        return -1;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = r->local_psn;
    attr.max_rd_atomic = 1;
    int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                   IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
    if (ibv_modify_qp(r->qp, &attr, rts_mask) != 0) {
        return -2;
    }
    return 0;
}

uint8_t *cocoon_rdma_tx_ptr(void *handle) {
    return ((CocoonRdma *)handle)->tx_buf;
}

uint8_t *cocoon_rdma_rx_ptr(void *handle) {
    return ((CocoonRdma *)handle)->rx_buf;
}

int cocoon_rdma_send(void *handle, uint32_t len, uint32_t imm_data) {
    CocoonRdma *r = (CocoonRdma *)handle;
    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr = (uint64_t)(uintptr_t)r->tx_buf;
    sge.length = len;
    sge.lkey = r->tx_mr->lkey;

    struct ibv_send_wr wr;
    struct ibv_send_wr *bad = NULL;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = 1;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.imm_data = htonl(imm_data);
    wr.sg_list = (len > 0) ? &sge : NULL;
    wr.num_sge = (len > 0) ? 1 : 0;
    wr.wr.rdma.remote_addr = r->peer_vaddr;
    wr.wr.rdma.rkey = r->peer_rkey;

    if (ibv_post_send(r->qp, &wr, &bad) != 0) {
        return -1;
    }
    struct ibv_wc wc;
    for (;;) {
        int n = ibv_poll_cq(r->send_cq, 1, &wc);
        if (n < 0) return -2;
        if (n > 0) {
            return (wc.status == IBV_WC_SUCCESS) ? 0 : -(int)wc.status - 100;
        }
    }
}

int cocoon_rdma_recv(void *handle, uint32_t *out_imm_data) {
    CocoonRdma *r = (CocoonRdma *)handle;
    struct ibv_wc wc;
    for (;;) {
        int n = ibv_poll_cq(r->recv_cq, 1, &wc);
        if (n < 0) return -2;
        if (n > 0) {
            if (wc.status != IBV_WC_SUCCESS) {
                return -(int)wc.status - 100;
            }
            *out_imm_data = ntohl(wc.imm_data);
            if (post_empty_recv(r) != 0) return -3;
            return 0;
        }
    }
}

void cocoon_rdma_close(void *handle) {
    if (!handle) return;
    CocoonRdma *r = (CocoonRdma *)handle;
    if (r->qp) ibv_destroy_qp(r->qp);
    if (r->rx_mr) ibv_dereg_mr(r->rx_mr);
    if (r->tx_mr) ibv_dereg_mr(r->tx_mr);
    free(r->rx_buf);
    free(r->tx_buf);
    if (r->recv_cq) ibv_destroy_cq(r->recv_cq);
    if (r->send_cq) ibv_destroy_cq(r->send_cq);
    if (r->pd) ibv_dealloc_pd(r->pd);
    if (r->ctx) ibv_close_device(r->ctx);
    free(r);
}
