"""Concise experiment descriptions, hypotheses and systems connections."""

STEPS = (
    "1. Understand the experiment and hypothesis",
    "2. Set up the experiment",
    "3. Run the experiment",
    "4. See results",
    "5. Analyze results and systems design",
)

ARRIVAL_STEPS = ('1. Understand the experiment', '2. Set up the experiment',
                 '3. Run the experiment', '4. See your results', '5. What did we learn?')

OVERHEAD_STEPS = ('1. Understand the investigation', '2. Set up the investigation',
                  '3. Run the investigation', '4. See results', '5. Analyze findings')
RESEARCH_QUESTIONS = {
    'minimal':'What timing costs remain when most neural calculations are removed?',
    'payload':'How does increasing interprocess payload size change performance?',
    'compute':'At which tested workload levels, if any, does the three-process pipeline outperform sequential execution?',
}
RESEARCH_HYPOTHESES = {
    'minimal':'Dispatch, timing and result handling may leave substantial response time even when most neural calculations are removed.',
    'payload':'Larger full-array transfers may change coordination time and capacity, but fixed costs can prevent proportional scaling.',
    'compute':'With enough artificial repeated work, overlapping batches may improve capacity, while individual responses can remain slower. A crossover is not guaranteed.',
}

EXPERIMENTS = {
    "arrival": {
        "number": 1,
        "title": "Processing Speed and Deadlines",
        "question": "Can the computer keep up when brain data arrives faster?",
        "intro": "I replay the same neural data at two speeds to see whether the computer keeps up.",
        "concept": "At 4× speed, batches arrive four times as often. Each batch still contains the same data and requires the same work.",
        "learn": "Scheduling affects when processing begins. P99 reveals slower responses that the average may hide.",
        "fixed": "93 recorded channels · sequential · 6 samples/batch · identical input batches at 1× and 4×",
        "hypothesis": "Faster arrivals may increase response latency and deadline misses because there is less time between batches.",
    },
    "channels": {
        "number": 2,
        "title": "Number of Brain Channels",
        "question": "Does processing more channels take longer?",
        "intro": "I vary how many recorded channels the computer processes in each batch.",
        "concept": "I compare 16, 64 and 93 recorded channels with the same pipeline and replay settings.",
        "learn": "Scalability is how performance changes as workload grows. Fixed scheduling costs can make response time grow unevenly.",
        "fixed": "Sequential · neural workload · 6 samples/batch · 1× replay · equal input duration",
        "hypothesis": "More channels may increase computation, but total response time may not rise proportionally.",
    },
    "architecture": {
        "number": 3,
        "title": "Sequential vs. Parallel Processing",
        "question": "Are three processes faster than one?",
        "intro": "I compare one process doing all three tasks with three processes sharing the tasks.",
        "concept": "Sequential processing finishes one batch at a time. The three-worker pipeline overlaps different batches but passes data through queues.",
        "learn": "Concurrency can improve throughput without reducing latency. Communication between processes adds cost.",
        "fixed": "93 recorded channels · same neural work · 6 samples/batch · matched inputs, outputs and repetitions",
        "hypothesis": "Parallel stages may improve throughput, while queue coordination may increase each batch's latency.",
    },
    "overhead": {
        "number": 4,
        "title": "Where Does Processing Time Go?",
        "question": "How much time goes to work versus coordination?",
        "intro": "I test whether delays come mainly from processing data or coordinating the pipeline.",
        "concept": "I compare minimal work, larger data transfers and increased computation using controlled tests.",
        "learn": "A bottleneck limits performance. Measured coordination includes multiple costs, not just Python or data serialization.",
        "fixed": "6 samples/batch · matched conditions and repetitions · consistent timing definitions",
        "hypothesis": "Increasing computation may make pipelining more worthwhile relative to coordination costs.",
    },
}

INVESTIGATIONS = {
    "minimal": (
        "A · Remove most of the computation",
        "Compare simple pass-through work with the neural pipeline. Coordination still takes time.",
    ),
    "payload": (
        "B · Move more data",
        "Test whether transferring larger arrays changes coordination time and throughput.",
    ),
    "compute": (
        "C · Increase computational work",
        "Repeat the same calculations to test when pipelining improves throughput. Decoding accuracy does not change.",
    ),
}
