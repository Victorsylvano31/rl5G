// Copyright (c) 2024 Seoul National University (SNU)
// Copyright (c) 2024 Centre Tecnologic de Telecomunicacions de Catalunya (CTTC)
//
// SPDX-License-Identifier: GPL-2.0-only

#pragma once

#include "nr-mac-scheduler-tdma-qos.h"
#include "nr-mac-scheduler-ue-info-ai.h"

#include "ns3/nr-export.h"

#include <deque>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ns3
{

/**
 * @ingroup scheduler
 * @brief The TDMA scheduler with AI implementation
 *
 * This class extends the NrMacSchedulerTdmaQos class and implements the AI
 * scheduler for the downlink and uplink. If the AI model is activated, the scheduler
 * uses the AI model to schedule the UEs. If the AI model is not activated, the scheduler
 * works in a similar manner as the QoS scheduler.
 *
 * When the AI model is activated, the scheduler sends observations to the OpenGymEnv
 * class in the ns3-gym module, which are used to train the AI model. The AI model then
 * sends back the weights for all flows of all UEs. The AI scheduler uses these weights
 * to schedule the UEs.
 *
 * The AI scheduler also sends rewards to the OpenGymEnv class, which are used
 * to train the AI model. All information needed by the gym is sent once through
 * the NotifyCb callback function for each iteration.
 *
 * Details in the class NrMacSchedulerUeInfoAI.
 */
class NR_EXPORT NrMacSchedulerTdmaAi : public NrMacSchedulerTdmaQos
{
    friend class NrTestSchedulerAiCase;

  public:
    /**
     * @brief GetTypeId
     * @return The TypeId of the class
     */
    static TypeId GetTypeId();

    /**
     * @brief NrMacSchedulerTdma constructor
     */
    NrMacSchedulerTdmaAi();

  protected:
    /**
     * @brief Create an UE representation of the type NrMacSchedulerUeInfoAi
     * @param params parameters
     * @return NrMacSchedulerUeInfo instance
     */
    std::shared_ptr<NrMacSchedulerUeInfo> CreateUeRepresentation(
        const NrMacCschedSapProvider::CschedUeConfigReqParameters& params) const override;

    /**
     * @brief Return the comparison function to sort DL UEs according to the scheduler policy
     * @return A pointer to NrMacSchedulerUeInfoAi::CompareUeWeightsDl if the AI model is activated,
     * otherwise, a pointer to NrMacSchedulerUeInfoQos::CompareUeWeightsDl
     */
    std::function<bool(const NrMacSchedulerNs3::UePtrAndBufferReq& lhs,
                       const NrMacSchedulerNs3::UePtrAndBufferReq& rhs)>
    GetUeCompareDlFn() const override;

    /**
     * @brief Return the comparison function to sort UL UEs according to the scheduler policy
     * @return A pointer to NrMacSchedulerUeInfoAi::CompareUeWeightsUl if the AI model is activated,
     * otherwise, a pointer to NrMacSchedulerUeInfoQos::CompareUeWeightsUl
     */
    std::function<bool(const NrMacSchedulerNs3::UePtrAndBufferReq& lhs,
                       const NrMacSchedulerNs3::UePtrAndBufferReq& rhs)>
    GetUeCompareUlFn() const override;

    /**
     * @brief Update DL metrics by calling NrMacSchedulerUeInfoQos::UpdateQosDlMetric
     * @param ue UE to update
     * @param assigned the amount of resources assigned
     * @param totAssigned the total amount of resources assigned in the slot
     */
    void AssignedDlResources(const NrMacSchedulerNs3::UePtrAndBufferReq& ue,
                             const FTResources& assigned,
                             const FTResources& totAssigned) const override;

    /**
     * @brief Update DL metrics by calling NrMacSchedulerUeInfoQos::UpdateQosDlMetric
     * @param ue UE to update (ue that didn't get any resources)
     * @param notAssigned the amount of resources not assigned
     * @param totAssigned the total amount of resources assigned in the slot
     */
    void NotAssignedDlResources(const NrMacSchedulerNs3::UePtrAndBufferReq& ue,
                                const FTResources& notAssigned,
                                const FTResources& totAssigned) const override;

    /**
     * @brief Update UL metrics by calling NrMacSchedulerUeInfoQos::UpdateQosUlMetric
     * @param ue UE to update
     * @param assigned the amount of resources assigned
     * @param totAssigned the total amount of resources assigned in the slot
     */
    void AssignedUlResources(const NrMacSchedulerNs3::UePtrAndBufferReq& ue,
                             const FTResources& assigned,
                             const FTResources& totAssigned) const override;

    /**
     * @brief Update UL metrics by calling NrMacSchedulerUeInfoQos::UpdateQosUlMetric
     * @param ue UE to update (ue that didn't get any resources)
     * @param notAssigned the amount of resources not assigned
     * @param totAssigned the total amount of resources assigned in the slot
     */
    void NotAssignedUlResources(const NrMacSchedulerNs3::UePtrAndBufferReq& ue,
                                const FTResources& notAssigned,
                                const FTResources& totAssigned) const override;

    /**
     * @brief Set the notify callback function for downlink
     * @param notifyCb The callback function to be set
     */
    void SetNotifyCbDl(NrMacSchedulerUeInfoAi::NotifyCb notifyCb);

    /**
     * @brief Set the notify callback function for uplink
     * @param notifyCb The callback function to be set
     */
    void SetNotifyCbUl(NrMacSchedulerUeInfoAi::NotifyCb notifyCb);

    /**
     * @brief Get UE observations for downlink
     * @param ueVector A vector containing pointers to active UEs and their corresponding buffer
     * requests
     * @return An Observation object representing the observations for all UEs
     */
    std::vector<NrMacSchedulerUeInfoAi::UeObservation> GetUeObservationsDl(
        const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const;

    /**
     * @brief Get UE observations for uplink
     * @param ueVector A vector containing pointers to active UEs and their corresponding buffer
     * requests
     * @return An Observation object representing the observations for all UEs
     */
    std::vector<NrMacSchedulerUeInfoAi::UeObservation> GetUeObservationsUl(
        const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const;

    /**
     * @brief Check if the downlink game is over
     * @return A boolean value indicating whether the downlink game is over (true) or not (false)
     */
    bool GetIsGameOverDl() const;

    /**
     * @brief Check if the uplink game is over
     * @return A boolean value indicating whether the downlink game is over (true) or not (false)
     */
    bool GetIsGameOverUl() const;

    /**
     * @brief Get rewards for downlink
     * @param ueVector A vector containing pointers to active UEs and their corresponding buffer
     * requests
     * @return A float value representing the calculated rewards
     */
    float GetUeRewardsDl(const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const;

    /**
     * @brief Get rewards for uplink
     * @param ueVector A vector containing pointers to active UEs and their corresponding buffer
     * requests
     * @return A float value representing the calculated rewards
     */
    float GetUeRewardsUl(const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const;

    /**
     * @brief Compute the reward of the DL decision window that just ended
     *
     * The reward is log(1 + T / Rref) - lambda * max(0, Jmin - J), where T is the total
     * throughput of the new data scheduled in the window and J is the Jain index of the
     * throughput of the UEs (1 if nothing was scheduled). The byte counters are then reset.
     *
     * @param ues All the registered UEs
     * @param numSlots The length of the window, in slots
     * @return the reward
     */
    float ComputeDlWindowReward(const std::vector<UePtrAndBufferReq>& ues, uint64_t numSlots) const;

    /**
     * @brief Compute the reward B (RewardMode 1) of the DL decision window that just ended
     *
     * r = log1p(D / Rref) - RewardJainPenalty * max(0, Jmin - Jlong) - RewardDelayPenalty * V,
     * where D is the total throughput of the window (Mbit/s), Jlong the Jain index of the UE
     * throughputs over the last FairnessWindowSlots slots, and V the share of the traffic LCs
     * (LCs with a positive delay budget that already had data) whose head-of-line delay
     * exceeds their delay budget at the decision instant. The byte counters are then reset.
     * The components are written in m_lastRewardInfo, sent to the gym as extra info.
     *
     * @param ues All the registered UEs, in increasing RNTI order
     * @param numSlots The length of the window, in slots
     * @return the reward
     */
    float ComputeDlWindowRewardB(const std::vector<UePtrAndBufferReq>& ues,
                                 uint64_t numSlots) const;

    /**
     * @brief Request a DL decision in the first DL slot of each decision window
     *
     * A window lasts DlDecisionPeriod slots. The weights are kept until the next decision.
     * The observations cover all the registered UEs in increasing RNTI order; an inactive UE
     * only reports its RNTI and average throughput.
     *
     * @param sfnSf The slot being scheduled
     * @param activeUe The UEs with pending data and an available HARQ process
     * @param ueMap All the registered UEs, by RNTI
     */
    void NotifyDlSlot(const SfnSf& sfnSf,
                      const ActiveUeMap& activeUe,
                      const std::unordered_map<uint16_t, UePtr>& ueMap) override;

    /**
     * @brief Call the notify callback function in the OpenGymEnv class
     * in the ns3-gym module for downlink
     * @param ueVector A vector containing pointers to active UEs and their corresponding buffer
     * requests
     */
    void CallNotifyDlFn(
        const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const override;

    /**
     * @brief Call the notify callback function in the OpenGymEnv class
     * in the ns3-gym module for uplink
     * @param ueVector A vector containing pointers to active UEs and their corresponding buffer
     * requests
     */
    void CallNotifyUlFn(
        const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const override;

    /**
     * @brief Update weights of all UEs for downlink
     * @param ueWeights An unordered map where the key is the UE's RNTI (Radio Network Temporary
     * Identifier) and the value is the UE's weights for all flows
     * @param ueVector A vector
     * containing pointers to active UEs and their corresponding buffer requests
     */
    void UpdateAllUeWeightsDl(
        const NrMacSchedulerUeInfoAi::Weights& ueWeights,
        const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const;

    /**
     * @brief Update weights of all UEs for uplink
     * @param ueWeights An unordered map where the key is the UE's RNTI (Radio Network Temporary
     * Identifier) and the value is the UE's weights for all flows
     * @param ueVector A vector
     * containing pointers to active UEs and their corresponding buffer requests
     */
    void UpdateAllUeWeightsUl(
        const NrMacSchedulerUeInfoAi::Weights& ueWeights,
        const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const;

  private:
    double m_alpha{0.0};                           //!< PF Fairness index
    NrMacSchedulerUeInfoAi::NotifyCb m_notifyCbDl; //!< Notify callback function for downlink
    NrMacSchedulerUeInfoAi::NotifyCb m_notifyCbUl; //!< Notify callback function for uplink
    uint16_t m_numerology{0};                      //!< Numerology
    uint32_t m_dlDecisionPeriod{5};                //!< DL decision window, in slots
    uint32_t m_dlDecisionMinUes{1};                //!< Registered UEs needed to start deciding
    std::optional<uint64_t> m_lastDlDecisionSlot;  //!< Slot of the last DL decision
    double m_rewardRefTput{10.0};                  //!< Reward reference throughput, in Mbit/s
    double m_rewardMinJain{0.7};                   //!< Jain index below which there is a penalty
    double m_rewardJainPenalty{1.0};               //!< Weight of the Jain index penalty
    // Scenario B. The defaults keep the previous behaviour.
    uint32_t m_rewardMode{0};           //!< 0: windowed reward (default), 1: reward B
    uint32_t m_fairnessWindowSlots{5};  //!< Length of the Jain index window of the reward B, in slots
    double m_rewardDelayPenalty{1.0};   //!< Weight of the delay-budget violation term V (reward B)
    uint32_t m_dlSortMode{0};           //!< 0: AI x QoS, 1: QoS (TdmaQos), 2: PF (TdmaPF), 3: PF x AI
    /// Per-window history for the long Jain index: (slots, bytes per UE in RNTI order)
    mutable std::deque<std::pair<uint64_t, std::vector<double>>> m_fairnessHistory;
    mutable std::set<std::pair<uint16_t, uint8_t>> m_trafficLcs; //!< (RNTI, LC) that had data
    mutable std::string m_lastRewardInfo;                       //!< Components of the reward B
};

} // namespace ns3
