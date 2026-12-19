// Copyright (c) 2024 Seoul National University (SNU)
// Copyright (c) 2024 Centre Tecnologic de Telecomunicacions de Catalunya (CTTC)
//
// SPDX-License-Identifier: GPL-2.0-only

#include "nr-mac-scheduler-tdma-ai.h"

#include "ns3/boolean.h"
#include "ns3/callback.h"
#include "ns3/double.h"
#include "ns3/log.h"
#include "ns3/uinteger.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <sstream>
#include <unordered_set>

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("NrMacSchedulerTdmaAi");
NS_OBJECT_ENSURE_REGISTERED(NrMacSchedulerTdmaAi);

TypeId
NrMacSchedulerTdmaAi::GetTypeId()
{
    static TypeId tid =
        TypeId("ns3::NrMacSchedulerTdmaAi")
            .SetParent<NrMacSchedulerTdmaQos>()
            .AddConstructor<NrMacSchedulerTdmaAi>()
            .AddAttribute("NotifyCbDl",
                          "The callback function to notify the AI model for the downlink",
                          CallbackValue(MakeNullCallback<NrMacSchedulerUeInfoAi::NotifyCb>()),
                          MakeCallbackAccessor(&NrMacSchedulerTdmaAi::m_notifyCbDl),
                          MakeCallbackChecker())
            .AddAttribute("NotifyCbUl",
                          "The callback function to notify the AI model for the uplink",
                          CallbackValue(MakeNullCallback<NrMacSchedulerUeInfoAi::NotifyCb>()),
                          MakeCallbackAccessor(&NrMacSchedulerTdmaAi::m_notifyCbUl),
                          MakeCallbackChecker())
            .AddAttribute("ActiveDlAi",
                          "The flag to activate the AI model for the downlink",
                          BooleanValue(false),
                          MakeBooleanAccessor(&NrMacSchedulerTdmaAi::m_activeDlAi),
                          MakeBooleanChecker())
            .AddAttribute("ActiveUlAi",
                          "The flag to activate the AI model for the uplink",
                          BooleanValue(false),
                          MakeBooleanAccessor(&NrMacSchedulerTdmaAi::m_activeUlAi),
                          MakeBooleanChecker())
            .AddAttribute("Numerology",
                          "The numerology of the carrier",
                          UintegerValue(0),
                          MakeUintegerAccessor(&NrMacSchedulerTdmaAi::m_numerology),
                          MakeUintegerChecker<uint16_t>())
            .AddAttribute("DlDecisionPeriod",
                          "Number of slots between two decisions of the downlink AI model",
                          UintegerValue(5),
                          MakeUintegerAccessor(&NrMacSchedulerTdmaAi::m_dlDecisionPeriod),
                          MakeUintegerChecker<uint32_t>(1))
            .AddAttribute("DlDecisionMinUes",
                          "Number of registered UEs needed before the first downlink decision",
                          UintegerValue(1),
                          MakeUintegerAccessor(&NrMacSchedulerTdmaAi::m_dlDecisionMinUes),
                          MakeUintegerChecker<uint32_t>(1))
            .AddAttribute("RewardRefThroughput",
                          "Reference throughput of the downlink reward, in Mbit/s",
                          DoubleValue(10.0),
                          MakeDoubleAccessor(&NrMacSchedulerTdmaAi::m_rewardRefTput),
                          MakeDoubleChecker<double>(1e-3))
            .AddAttribute("RewardMinJain",
                          "Jain index below which the downlink reward is penalized",
                          DoubleValue(0.7),
                          MakeDoubleAccessor(&NrMacSchedulerTdmaAi::m_rewardMinJain),
                          MakeDoubleChecker<double>(0.0, 1.0))
            .AddAttribute("RewardJainPenalty",
                          "Weight of the Jain index penalty in the downlink reward",
                          DoubleValue(1.0),
                          MakeDoubleAccessor(&NrMacSchedulerTdmaAi::m_rewardJainPenalty),
                          MakeDoubleChecker<double>(0.0))
            // Scenario B. The defaults keep the previous behaviour exactly.
            .AddAttribute("RewardMode",
                          "Downlink reward: 0 = windowed throughput/Jain reward (default), "
                          "1 = reward B (long-window Jain index and delay-budget violations)",
                          UintegerValue(0),
                          MakeUintegerAccessor(&NrMacSchedulerTdmaAi::m_rewardMode),
                          MakeUintegerChecker<uint32_t>(0, 1))
            .AddAttribute("FairnessWindowSlots",
                          "Length, in slots, of the sliding window of the Jain index of the "
                          "reward B (RewardMode 1)",
                          UintegerValue(5),
                          MakeUintegerAccessor(&NrMacSchedulerTdmaAi::m_fairnessWindowSlots),
                          MakeUintegerChecker<uint32_t>(1))
            .AddAttribute("RewardDelayPenalty",
                          "Weight of the delay-budget violation share V in the reward B "
                          "(RewardMode 1)",
                          DoubleValue(1.0),
                          MakeDoubleAccessor(&NrMacSchedulerTdmaAi::m_rewardDelayPenalty),
                          MakeDoubleChecker<double>(0.0))
            .AddAttribute("DlSortMode",
                          "DL sorting: 0 = AI weight x QoS weight (default), 1 = QoS metric only "
                          "(same as NrMacSchedulerTdmaQos), 2 = PF metric only (same as "
                          "NrMacSchedulerTdmaPF), 3 = PF metric x AI weight (residual correction of "
                          "TdmaPF). Modes 1 and 2 ignore the AI weights; they measure the native "
                          "schedulers with the same reward code",
                          UintegerValue(0),
                          MakeUintegerAccessor(&NrMacSchedulerTdmaAi::m_dlSortMode),
                          MakeUintegerChecker<uint32_t>(0, 3));
    return tid;
}

NrMacSchedulerTdmaAi::NrMacSchedulerTdmaAi()
    : NrMacSchedulerTdmaQos()
{
}

std::shared_ptr<NrMacSchedulerUeInfo>
NrMacSchedulerTdmaAi::CreateUeRepresentation(
    const NrMacCschedSapProvider::CschedUeConfigReqParameters& params) const
{
    NS_LOG_FUNCTION(this);
    // Modes 1 and 2 use the FairnessIndex attribute, as NrMacSchedulerTdmaQos and TdmaPF do
    return std::make_shared<NrMacSchedulerUeInfoAi>(
        m_dlSortMode == 0 ? m_alpha : NrMacSchedulerTdmaQos::m_alpha,
        m_numerology,
        params.m_rnti,
        params.m_beamId,
        std::bind(&NrMacSchedulerTdmaAi::GetNumRbPerRbg, this));
}

std::function<bool(const NrMacSchedulerNs3::UePtrAndBufferReq& lhs,
                   const NrMacSchedulerNs3::UePtrAndBufferReq& rhs)>
NrMacSchedulerTdmaAi::GetUeCompareDlFn() const
{
    if (m_dlSortMode == 1)
    {
        return NrMacSchedulerUeInfoQos::CompareUeWeightsDl;
    }
    if (m_dlSortMode == 2)
    {
        // Same metric as NrMacSchedulerUeInfoPF::CompareUeWeightsDl
        return [](const NrMacSchedulerNs3::UePtrAndBufferReq& lue,
                  const NrMacSchedulerNs3::UePtrAndBufferReq& rue) {
            auto l = dynamic_cast<NrMacSchedulerUeInfoQos*>(lue.first.get());
            auto r = dynamic_cast<NrMacSchedulerUeInfoQos*>(rue.first.get());
            const double lPf =
                std::pow(l->m_potentialTputDl, l->m_alpha) / std::max(1E-9, l->m_avgTputDl);
            const double rPf =
                std::pow(r->m_potentialTputDl, r->m_alpha) / std::max(1E-9, r->m_avgTputDl);
            return lPf > rPf;
        };
    }
    if (m_dlSortMode == 3)
    {
        return NrMacSchedulerUeInfoAi::CompareUeWeightsPfDl;
    }
    if (m_activeDlAi)
    {
        return NrMacSchedulerUeInfoAi::CompareUeWeightsDl;
    }
    return NrMacSchedulerUeInfoQos::CompareUeWeightsDl;
}

std::function<bool(const NrMacSchedulerNs3::UePtrAndBufferReq& lhs,
                   const NrMacSchedulerNs3::UePtrAndBufferReq& rhs)>
NrMacSchedulerTdmaAi::GetUeCompareUlFn() const
{
    if (m_activeUlAi)
    {
        return NrMacSchedulerUeInfoAi::CompareUeWeightsUl;
    }
    return NrMacSchedulerUeInfoQos::CompareUeWeightsUl;
}

void
NrMacSchedulerTdmaAi::AssignedDlResources(const NrMacSchedulerNs3::UePtrAndBufferReq& ue,
                                          [[maybe_unused]] const FTResources& assigned,
                                          const FTResources& totAssigned) const
{
    NS_LOG_FUNCTION(this);
    auto uePtr = std::dynamic_pointer_cast<NrMacSchedulerUeInfoAi>(ue.first);
    if (m_dlSortMode != 0)
    {
        uePtr->UpdateDlQosMetric(totAssigned, m_timeWindow); // as NrMacSchedulerTdmaQos
        return;
    }
    uePtr->UpdateDlAiMetric(true, totAssigned, m_timeWindow);
}

void
NrMacSchedulerTdmaAi::NotAssignedDlResources(const NrMacSchedulerNs3::UePtrAndBufferReq& ue,
                                             [[maybe_unused]] const FTResources& notAssigned,
                                             const FTResources& totAssigned) const
{
    NS_LOG_FUNCTION(this);
    auto uePtr = std::dynamic_pointer_cast<NrMacSchedulerUeInfoAi>(ue.first);
    if (m_dlSortMode != 0)
    {
        uePtr->UpdateDlQosMetric(totAssigned, m_timeWindow); // as NrMacSchedulerTdmaQos
        return;
    }
    uePtr->UpdateDlAiMetric(false, totAssigned, m_timeWindow);
}

void
NrMacSchedulerTdmaAi::AssignedUlResources(const NrMacSchedulerNs3::UePtrAndBufferReq& ue,
                                          [[maybe_unused]] const FTResources& assigned,
                                          const FTResources& totAssigned) const
{
    NS_LOG_FUNCTION(this);
    auto uePtr = std::dynamic_pointer_cast<NrMacSchedulerUeInfoAi>(ue.first);
    uePtr->UpdateUlAiMetric(true, totAssigned, m_timeWindow);
}

void
NrMacSchedulerTdmaAi::NotAssignedUlResources(const NrMacSchedulerNs3::UePtrAndBufferReq& ue,
                                             [[maybe_unused]] const FTResources& notAssigned,
                                             const FTResources& totAssigned) const
{
    NS_LOG_FUNCTION(this);
    auto uePtr = std::dynamic_pointer_cast<NrMacSchedulerUeInfoAi>(ue.first);
    uePtr->UpdateUlAiMetric(false, totAssigned, m_timeWindow);
}

void
NrMacSchedulerTdmaAi::SetNotifyCbDl(NrMacSchedulerUeInfoAi::NotifyCb notifyCb)
{
    NS_LOG_FUNCTION(this);
    m_notifyCbDl = notifyCb;
    m_activeDlAi = true;
}

void
NrMacSchedulerTdmaAi::SetNotifyCbUl(NrMacSchedulerUeInfoAi::NotifyCb notifyCb)
{
    NS_LOG_FUNCTION(this);
    m_notifyCbUl = notifyCb;
    m_activeUlAi = true;
}

std::vector<NrMacSchedulerUeInfoAi::UeObservation>
NrMacSchedulerTdmaAi::GetUeObservationsDl(
    const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const
{
    NS_LOG_FUNCTION(this);
    std::vector<NrMacSchedulerUeInfoAi::UeObservation> observations;
    for (const auto& ue : ueVector)
    {
        auto uePtr = std::dynamic_pointer_cast<NrMacSchedulerUeInfoAi>(ue.first);
        observations.emplace_back(uePtr->GetDlObservation());
    }
    return observations;
}

std::vector<NrMacSchedulerUeInfoAi::UeObservation>
NrMacSchedulerTdmaAi::GetUeObservationsUl(
    const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const
{
    NS_LOG_FUNCTION(this);
    std::vector<NrMacSchedulerUeInfoAi::UeObservation> observations;
    for (const auto& ue : ueVector)
    {
        auto uePtr = std::dynamic_pointer_cast<NrMacSchedulerUeInfoAi>(ue.first);
        observations.emplace_back(uePtr->GetUlObservation());
    }
    return observations;
}

bool
NrMacSchedulerTdmaAi::GetIsGameOverDl() const
{
    return false;
}

bool
NrMacSchedulerTdmaAi::GetIsGameOverUl() const
{
    return false;
}

float
NrMacSchedulerTdmaAi::GetUeRewardsDl(
    const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const
{
    NS_LOG_FUNCTION(this);
    float reward = 0.0;
    float penalty = 0.0;
    for (const auto& ue : ueVector)
    {
        auto uePtr = std::dynamic_pointer_cast<NrMacSchedulerUeInfoAi>(ue.first);
        float ueReward = uePtr->GetDlReward();
        if (ueReward <= 0)
        {
            penalty += ueReward;
        }
        else
        {
            reward = ueReward;
        }
    }
    if (ueVector.size() > 1)
    {
        reward += penalty / (ueVector.size() - 1);
    }
    return reward;
}

float
NrMacSchedulerTdmaAi::GetUeRewardsUl(
    const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const
{
    NS_LOG_FUNCTION(this);
    float reward = 0.0;
    for (const auto& ue : ueVector)
    {
        auto uePtr = std::dynamic_pointer_cast<NrMacSchedulerUeInfoAi>(ue.first);
        reward += uePtr->GetUlReward();
    }
    return reward;
}

float
NrMacSchedulerTdmaAi::ComputeDlWindowReward(const std::vector<UePtrAndBufferReq>& ues,
                                            uint64_t numSlots) const
{
    NS_LOG_FUNCTION(this << numSlots);
    const double windowUs = numSlots * 1000.0 / (1 << m_numerology);
    double sum = 0.0;
    double sumSquares = 0.0;
    for (const auto& ue : ues)
    {
        const double tput = ue.first->m_dlNewDataBytes * 8 / windowUs; // Mbit/s
        sum += tput;
        sumSquares += tput * tput;
        ue.first->m_dlNewDataBytes = 0;
    }
    const double jain = sumSquares > 0.0 ? sum * sum / (ues.size() * sumSquares) : 1.0;
    return std::log1p(sum / m_rewardRefTput) -
           m_rewardJainPenalty * std::max(0.0, m_rewardMinJain - jain);
}

float
NrMacSchedulerTdmaAi::ComputeDlWindowRewardB(const std::vector<UePtrAndBufferReq>& ues,
                                             uint64_t numSlots) const
{
    NS_LOG_FUNCTION(this << numSlots);
    const double slotUs = 1000.0 / (1 << m_numerology);
    const double windowUs = numSlots * slotUs;
    std::vector<double> bytes;
    double sum = 0.0;
    double sumSquares = 0.0;
    for (const auto& ue : ues)
    {
        const double b = static_cast<double>(ue.first->m_dlNewDataBytes);
        const double tput = b * 8 / windowUs; // Mbit/s
        bytes.push_back(b);
        sum += tput;
        sumSquares += tput * tput;
        ue.first->m_dlNewDataBytes = 0;
    }
    const double jainWindow = sumSquares > 0.0 ? sum * sum / (ues.size() * sumSquares) : 1.0;

    // Long sliding window of the Jain index
    if (!m_fairnessHistory.empty() && m_fairnessHistory.back().second.size() != bytes.size())
    {
        m_fairnessHistory.clear();
    }
    m_fairnessHistory.emplace_back(numSlots, bytes);
    uint64_t totalSlots = 0;
    for (const auto& h : m_fairnessHistory)
    {
        totalSlots += h.first;
    }
    while (m_fairnessHistory.size() > 1 &&
           totalSlots - m_fairnessHistory.front().first >= m_fairnessWindowSlots)
    {
        totalSlots -= m_fairnessHistory.front().first;
        m_fairnessHistory.pop_front();
    }
    double longSum = 0.0;
    double longSumSquares = 0.0;
    for (std::size_t i = 0; i < bytes.size(); i++)
    {
        double b = 0.0;
        for (const auto& h : m_fairnessHistory)
        {
            b += h.second[i];
        }
        const double tput = b * 8 / (totalSlots * slotUs);
        longSum += tput;
        longSumSquares += tput * tput;
    }
    const double jainLong =
        longSumSquares > 0.0 ? longSum * longSum / (bytes.size() * longSumSquares) : 1.0;

    // Share of the traffic LCs whose head-of-line delay exceeds their delay budget
    uint32_t late = 0;
    uint32_t lateCritical = 0;
    uint32_t numCritical = 0;
    for (const auto& ue : ues)
    {
        for (const auto& ueLcg : ue.first->m_dlLCG)
        {
            for (const auto lcId : ueLcg.second->GetLCId())
            {
                const auto& lc = ueLcg.second->GetLC(lcId);
                const int64_t budget = lc->m_delayBudget.GetMilliSeconds();
                if (budget <= 0)
                {
                    continue;
                }
                const bool critical =
                    lc->m_resourceType == nr::LogicalChannelConfigListElement_s::QBT_DGBR ||
                    lc->m_resourceType == nr::LogicalChannelConfigListElement_s::QBT_GBR;
                if (lc->GetTotalSize() > 0)
                {
                    m_trafficLcs.emplace(ue.first->m_rnti, lcId);
                }
                if (!m_trafficLcs.contains({ue.first->m_rnti, lcId}))
                {
                    continue;
                }
                numCritical += critical;
                if (lc->GetTotalSize() > 0 && lc->m_rlcTransmissionQueueHolDelay > budget)
                {
                    late++;
                    lateCritical += critical;
                }
            }
        }
    }
    const double v = m_trafficLcs.empty() ? 0.0 : static_cast<double>(late) / m_trafficLcs.size();
    const double vCritical = numCritical == 0 ? 0.0 : static_cast<double>(lateCritical) / numCritical;
    const double reward = std::log1p(sum / m_rewardRefTput) -
                          m_rewardJainPenalty * std::max(0.0, m_rewardMinJain - jainLong) -
                          m_rewardDelayPenalty * std::min(1.0, v);

    std::ostringstream info;
    info << std::setprecision(6) << "D=" << sum << ";Jw=" << jainWindow << ";Jl=" << jainLong
         << ";V=" << v << ";Vc=" << vCritical << ";r=" << reward;
    m_lastRewardInfo = info.str();
    return static_cast<float>(reward);
}

void
NrMacSchedulerTdmaAi::NotifyDlSlot(const SfnSf& sfnSf,
                                   const ActiveUeMap& activeUe,
                                   const std::unordered_map<uint16_t, UePtr>& ueMap)
{
    NS_LOG_FUNCTION(this << sfnSf);
    const uint64_t slot = sfnSf.Normalize();
    if (m_notifyCbDl.IsNull() || !m_activeDlAi || ueMap.size() < m_dlDecisionMinUes ||
        (m_lastDlDecisionSlot &&
         *m_lastDlDecisionSlot / m_dlDecisionPeriod == slot / m_dlDecisionPeriod))
    {
        return;
    }

    std::unordered_set<uint16_t> activeRntis;
    for (const auto& ue : GetUeVectorFromActiveUeMap(activeUe))
    {
        activeRntis.insert(ue.first->m_rnti);
    }

    std::vector<UePtrAndBufferReq> allUes;
    for (const auto& [rnti, ue] : ueMap)
    {
        allUes.emplace_back(ue, 0);
    }
    std::sort(allUes.begin(), allUes.end(), [](const auto& l, const auto& r) {
        return l.first->m_rnti < r.first->m_rnti;
    });

    // The bytes scheduled before the first decision are discarded
    const uint64_t numSlots = m_lastDlDecisionSlot ? slot - *m_lastDlDecisionSlot : 1;
    const float windowReward = m_rewardMode == 1 ? ComputeDlWindowRewardB(allUes, numSlots)
                                                 : ComputeDlWindowReward(allUes, numSlots);
    const float reward = m_lastDlDecisionSlot ? windowReward : 0.0F;
    if (m_rewardMode == 1 && !m_lastDlDecisionSlot)
    {
        m_fairnessHistory.clear(); // the bytes before the first decision are discarded
        m_lastRewardInfo.clear();
    }
    m_lastDlDecisionSlot = slot;

    std::vector<NrMacSchedulerUeInfoAi::UeObservation> observations;
    for (const auto& ue : allUes)
    {
        auto uePtr = std::dynamic_pointer_cast<NrMacSchedulerUeInfoAi>(ue.first);
        if (activeRntis.contains(uePtr->m_rnti))
        {
            observations.emplace_back(uePtr->GetDlObservation());
        }
        else
        {
            NrMacSchedulerUeInfoAi::UeObservation idle{};
            idle.rnti = uePtr->m_rnti;
            idle.avgTput = static_cast<float>(uePtr->m_avgTputDl);
            uePtr->FillDlExtraObservation(idle);
            observations.emplace_back(idle);
        }
    }

    m_notifyCbDl(observations,
                 GetIsGameOverDl(),
                 reward,
                 m_rewardMode == 1 ? m_lastRewardInfo : std::string(),
                 [this, allUes](const NrMacSchedulerUeInfoAi::Weights& weights) {
                     UpdateAllUeWeightsDl(weights, allUes);
                 });
}

void
NrMacSchedulerTdmaAi::CallNotifyDlFn(
    const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const
{
    NS_LOG_FUNCTION(this);
    if (!m_notifyCbDl.IsNull())
    {
        std::string extraInfo = "";
        NrMacSchedulerUeInfoAi::UpdateAllUeWeightsFn updateWeightsFn =
            std::bind(&NrMacSchedulerTdmaAi::UpdateAllUeWeightsDl,
                      this,
                      std::placeholders::_1,
                      ueVector);
        m_notifyCbDl(GetUeObservationsDl(ueVector),
                     GetIsGameOverDl(),
                     GetUeRewardsDl(ueVector),
                     extraInfo,
                     updateWeightsFn);
    }
}

void
NrMacSchedulerTdmaAi::CallNotifyUlFn(
    const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const
{
    NS_LOG_FUNCTION(this);
    if (!m_notifyCbUl.IsNull())
    {
        std::string extraInfo = "";
        NrMacSchedulerUeInfoAi::UpdateAllUeWeightsFn updateWeightsFn =
            std::bind(&NrMacSchedulerTdmaAi::UpdateAllUeWeightsUl,
                      this,
                      std::placeholders::_1,
                      ueVector);
        m_notifyCbUl(GetUeObservationsUl(ueVector),
                     GetIsGameOverUl(),
                     GetUeRewardsUl(ueVector),
                     extraInfo,
                     updateWeightsFn);
    }
}

void
NrMacSchedulerTdmaAi::UpdateAllUeWeightsDl(
    const NrMacSchedulerUeInfoAi::Weights& ueWeights,
    const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const
{
    NS_LOG_FUNCTION(this);
    for (const auto& ue : ueVector)
    {
        auto uePtr = std::dynamic_pointer_cast<NrMacSchedulerUeInfoAi>(ue.first);
        uePtr->UpdateDlWeight(ueWeights.at(uePtr->m_rnti));
    }
}

void
NrMacSchedulerTdmaAi::UpdateAllUeWeightsUl(
    const NrMacSchedulerUeInfoAi::Weights& ueWeights,
    const std::vector<NrMacSchedulerNs3::UePtrAndBufferReq>& ueVector) const
{
    NS_LOG_FUNCTION(this);
    for (const auto& ue : ueVector)
    {
        auto uePtr = std::dynamic_pointer_cast<NrMacSchedulerUeInfoAi>(ue.first);
        uePtr->UpdateUlWeight(ueWeights.at(uePtr->m_rnti));
    }
}

} // namespace ns3
